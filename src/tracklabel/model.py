"""Frozen-feature E005 full-multimodal BiLSTM classifier."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.checkpoint import checkpoint


ARMS = ("g", "g-rgb", "g-utonia", "g-rgb-utonia")
ARM_FLAGS = {
    "g": ("geometry_valid",),
    "g-rgb": ("geometry_valid", "rgb_valid"),
    "g-utonia": ("geometry_valid", "lidar_valid"),
    "g-rgb-utonia": ("geometry_valid", "rgb_valid", "lidar_valid"),
}
TEMPORAL_BLOCKS = ("bilstm-96", "framewise-mlp")


def _frame_chunks(counts: list[int], max_frames: int, max_padded_tokens: int,
                  *, sort_by_size: bool = False):
    chunk, maximum = [], 0
    order = range(len(counts))
    if sort_by_size:
        order = sorted(order, key=counts.__getitem__, reverse=True)
    for index in order:
        count = counts[index]
        if not count:
            continue
        if count > max_padded_tokens:
            raise ValueError("Single spatial frame exceeds calibrated token ceiling")
        next_maximum = max(maximum, count)
        if chunk and (len(chunk) == max_frames or (len(chunk) + 1) * next_maximum > max_padded_tokens):
            yield chunk
            chunk, maximum = [], 0
        chunk.append(index)
        maximum = max(maximum, count)
    if chunk:
        yield chunk


class BiLSTMTemporalBlock(nn.Module):
    """E002f packed BiLSTM temporal block used by the E005 checkpoint."""

    def __init__(self, dropout: float = .1):
        super().__init__()
        self.lstm = nn.LSTM(128, 96, num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(192, 128)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        lengths = valid.sum(-1)
        expected = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        if (lengths <= 0).any() or not torch.equal(valid, expected):
            raise ValueError("BiLSTM requires nonempty contiguous complete-track masks")
        packed = pack_padded_sequence(x, lengths.detach().cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.lstm(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=x.shape[1])
        encoded = self.projection(self.dropout(encoded))
        return encoded.masked_fill(~valid[..., None], 0.)


class FramewiseMLPTemporalBlock(nn.Module):
    """Apply the same two-layer MLP independently at every timestep."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(128, 771), nn.GELU(), nn.Dropout(.1), nn.Linear(771, 128))

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.layers(x).masked_fill(~valid[..., None], 0.)


class SpatialReadout(nn.Module):
    """E005 one-query, four-head attention over a frame's projected tokens."""

    def __init__(self, *, folded_attention: bool = False):
        super().__init__()
        self.folded_attention = folded_attention
        self.seed = nn.Parameter(torch.randn(1, 128) * .02)
        self.seed_norm = nn.LayerNorm(128)
        self.q = nn.Linear(128, 128, bias=False)
        self.k = nn.Linear(128, 128, bias=False)
        self.v = nn.Linear(128, 128, bias=False)
        self.out = nn.Linear(128, 128, bias=False)
        self.norm_ffn = nn.LayerNorm(128)
        self.ffn = nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 128))
        self.dropout = nn.Dropout(.1)

    def forward(self, frames: list[torch.Tensor], seed: torch.Tensor | None = None) -> torch.Tensor:
        seed = self.seed if seed is None else seed
        h = pad_sequence(frames, batch_first=True)
        valid = torch.arange(h.shape[1], device=h.device)[None, :] < torch.tensor(
            [len(frame) for frame in frames], device=h.device)[:, None]
        b, n, _ = h.shape
        query = self.q(self.seed_norm(seed))
        if self.folded_attention:
            # With one query, absorb K into Q; linear V commutes with weighted pooling.
            q = torch.einsum("hd,hdw->hw", query.reshape(4, 32), self.k.weight.reshape(4, 32, 128)) * 32 ** -.5
            scores = F.linear(h, q).transpose(1, 2)
            weights = scores.masked_fill(~valid[:, None, :], float("-inf")).softmax(dim=-1)
            pooled = F.dropout(weights, p=.1, training=self.training).bmm(h)
            y = torch.einsum("bhw,hdw->bhd", pooled, self.v.weight.reshape(4, 32, 128))
        else:
            q = query.reshape(1, 1, 4, 32).transpose(1, 2).expand(b, -1, -1, -1)
            k, v = (linear(h).reshape(b, n, 4, 32).transpose(1, 2) for linear in (self.k, self.v))
            with sdpa_kernel(SDPBackend.MATH):
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :],
                    dropout_p=.1 if self.training else 0.).transpose(1, 2)
        u = seed + self.dropout(self.out(y.reshape(b, 128)))
        return u + self.dropout(self.ffn(self.norm_ffn(u)))


class RGBPatchReadout(SpatialReadout):
    def __init__(self, *, folded_attention: bool = False):
        super().__init__(folded_attention=folded_attention)
        self.feature_norm = nn.LayerNorm(768)
        self.project = nn.Linear(772, 128)
        self.token_norm = nn.LayerNorm(128)

    def project_frames(self, frames: list[torch.Tensor]) -> list[torch.Tensor]:
        joined = torch.cat(frames)
        x = torch.cat((self.feature_norm(joined[:, :768]), joined[:, 768:]), -1)
        projected = self.token_norm(self.project(x))
        return list(projected.split([len(frame) for frame in frames]))


class UtoniaReadout(SpatialReadout):
    def __init__(self, *, folded_attention: bool = False):
        super().__init__(folded_attention=folded_attention)
        self.stage3_norm = nn.LayerNorm(72)
        self.stage5_norm = nn.LayerNorm(216)
        self.stage3 = nn.Linear(77, 128)
        self.stage5 = nn.Linear(221, 128)
        self.level = nn.Parameter(torch.randn(2, 128) * .02)
        self.token_norm = nn.LayerNorm(128)

    def project_frames(self, stage3: list[torch.Tensor], stage5: list[torch.Tensor]) -> list[torch.Tensor]:
        frames = []
        for x3, x5 in zip(stage3, stage5, strict=True):
            h3 = self.stage3(torch.cat((self.stage3_norm(x3[:, :72]), x3[:, 72:]), -1)) + self.level[0]
            h5 = self.stage5(torch.cat((self.stage5_norm(x5[:, :216]), x5[:, 216:]), -1)) + self.level[1]
            frames.append(self.token_norm(torch.cat((h3, h5), 0)))
        return frames

    def project_packed(self, stage3: list[torch.Tensor], stage5: list[torch.Tensor],
                       device: torch.device) -> list[torch.Tensor]:
        x3, x5 = (torch.cat(frames).to(device=device, dtype=torch.float32) for frames in (stage3, stage5))
        projected, = self.project_frames([x3], [x5])
        level3, level5 = projected.split((len(x3), len(x5)))
        h3 = level3.split([len(frame) for frame in stage3])
        h5 = level5.split([len(frame) for frame in stage5])
        return [torch.cat((a, b)) for a, b in zip(h3, h5, strict=True)]


class E005Model(nn.Module):
    """E005 input-to-logit path for one frozen-feature arm and temporal block."""

    def __init__(self, profile: dict, arm: str = "g-rgb-utonia", temporal: str = "bilstm-96"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown E005 arm: {arm}")
        if temporal not in TEMPORAL_BLOCKS:
            raise ValueError(f"Unknown E005 temporal block: {temporal}")
        if temporal == "framewise-mlp" and arm != "g-rgb-utonia":
            raise ValueError("framewise-mlp is supported only for the full E005 arm")
        if (not isinstance(profile, dict) or profile.get("frame_chunk", 0) < 1
                or profile.get("frame_tokens", 0) < 1 or profile.get("ordinary_tokens", 0) < 1):
            raise ValueError("Expected positive frame_chunk, frame_tokens and ordinary_tokens profile limits")
        self.arm, self.temporal_name, self.profile = arm, temporal, dict(profile)
        folded = profile.get("fold_single_query", False)
        packed = profile.get("pack_lidar_projection", False)
        sorted_frames = profile.get("sort_frames_by_tokens", False)
        if any(type(value) is not bool for value in (folded, packed, sorted_frames)):
            raise ValueError("Spatial execution flags must be booleans")
        self.pack_lidar_projection = packed
        self.sort_frames_by_tokens = sorted_frames

        has_rgb = "rgb" in arm
        has_lidar = "utonia" in arm
        self.geometry = nn.Sequential(nn.Linear(20, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.geometry_norm = nn.LayerNorm(64)
        self.rgb = RGBPatchReadout(folded_attention=folded) if has_rgb else None
        self.rgb_norm = nn.LayerNorm(128) if has_rgb else None
        self.rgb_branch_dropout = nn.Dropout1d(.5) if has_rgb else None
        self.lidar = UtoniaReadout(folded_attention=folded) if has_lidar else None
        self.lidar_norm = nn.LayerNorm(128) if has_lidar else None
        self.fusion = nn.Linear(64 + 128 * int(has_rgb) + 128 * int(has_lidar) + len(ARM_FLAGS[arm]), 128)
        self.temporal = BiLSTMTemporalBlock(.1)
        if temporal == "framewise-mlp":
            # Preserve the seed-0 initialization of every layer after the old BiLSTM.
            # The original implementation first initialized the BiLSTM, then created
            # this MLP inside fork_rng so its weights do not advance the global stream.
            with torch.random.fork_rng(devices=[]):
                self.temporal = FramewiseMLPTemporalBlock()
        self.final_norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, 4)

    def _chunks(self, counts: list[int]):
        return _frame_chunks(counts, self.profile["frame_chunk"], self.profile["frame_tokens"],
                             sort_by_size=self.sort_frames_by_tokens)

    def _padded_tokens(self, counts: list[int]) -> int:
        return sum(len(indices) * max(counts[index] for index in indices)
                   for indices in self._chunks(counts))

    def _readout(self, module: SpatialReadout, counts: list[int], inputs, project,
                 mode: str) -> torch.Tensor:
        device = self.head.weight.device
        result = self.head.weight.new_zeros((len(counts), 128))
        for indices in self._chunks(counts):
            cpu_inputs = inputs(indices)

            def encode(*values, frame_indices=tuple(indices)):
                return module(project(frame_indices, values[:-1]), values[-1])

            descriptor = (checkpoint(encode, *cpu_inputs, module.seed, use_reentrant=False)
                          if mode == "recompute" and self.training and torch.is_grad_enabled()
                          else encode(*cpu_inputs, module.seed))
            result = result.index_copy(0, torch.tensor(indices, device=device), descriptor)
        return result

    def _project_lidar(self, values: list[torch.Tensor], device: torch.device) -> list[torch.Tensor]:
        stage3, stage5 = values[::2], values[1::2]
        if self.pack_lidar_projection:
            return self.lidar.project_packed(stage3, stage5, device)
        return self.lidar.project_frames(
            [x.to(device=device, dtype=torch.float32) for x in stage3],
            [x.to(device=device, dtype=torch.float32) for x in stage5])

    @staticmethod
    def _check_tokens(frames: list[torch.Tensor], width: int, valid: list[bool], *,
                      patch: bool = False, allow_empty: bool = False) -> None:
        if len(frames) != len(valid):
            raise ValueError("Spatial token slots do not match temporal padding")
        for tokens, present in zip(frames, valid, strict=True):
            if (not isinstance(tokens, torch.Tensor) or tokens.device.type != "cpu" or tokens.ndim != 2
                    or tokens.shape[1] != width or tokens.dtype not in (torch.float16, torch.float32)):
                raise ValueError("Invalid cached spatial tokens")
            if ((not present and tokens.shape[0] > 0) or (present and tokens.shape[0] == 0 and not allow_empty)
                    or (patch and present and tokens.shape[0] != 256)):
                raise ValueError("Spatial validity flags and token sets disagree")

    def forward(self, batch: dict[str, object], *, mode: str | None = None,
                return_features: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if mode not in (None, "ordinary", "recompute"):
            raise ValueError("Unknown E005 spatial execution mode")
        device = self.head.weight.device
        geometry, flags = (batch[key].to(device=device, dtype=torch.float32) for key in ("geometry", "flags"))
        lengths = batch["lengths"]
        if (geometry.ndim != 3 or geometry.shape[-1] != 20 or geometry.shape[0] == 0
                or lengths.device.type != "cpu" or lengths.dtype != torch.int64
                or lengths.shape != (geometry.shape[0],)):
            raise ValueError("Invalid geometry/lengths shapes")
        b, t, _ = geometry.shape
        if flags.shape != (b, t, len(ARM_FLAGS[self.arm])):
            raise ValueError("Invalid E005 validity flags for model arm")
        if (lengths <= 0).any() or (lengths > t).any():
            raise ValueError("Invalid complete-track lengths")
        valid = torch.arange(t, device=device)[None, :] < lengths.to(device)[:, None]
        if (not torch.isfinite(geometry[valid]).all() or not torch.isfinite(flags[valid]).all()
                or not ((flags[valid] == 0) | (flags[valid] == 1)).all()):
            raise ValueError("Nonfinite features or invalid branch flags")
        geometry = geometry.masked_fill(~valid[..., None], 0.)
        flags = flags.masked_fill(~valid[..., None], 0.)
        g = self.geometry_norm(self.geometry(geometry)) * flags[..., :1]

        descriptors = [g]
        token_counts = []
        if self.rgb is not None:
            rgb_frames = batch["rgb_frames"]
            rgb_valid = (flags[..., 1].bool() & valid).reshape(-1).tolist()
            self._check_tokens(rgb_frames, 772, rgb_valid, patch=True)
            rgb_counts = [len(x) for x in rgb_frames]
            token_counts.append(rgb_counts)
        else:
            rgb_frames, rgb_counts = None, []

        if self.lidar is not None:
            stage3, stage5 = batch["lidar_levels"]
            lidar_index = 2 if self.rgb is not None else 1
            lidar_valid = (flags[..., lidar_index].bool() & valid).reshape(-1).tolist()
            self._check_tokens(stage3, 77, lidar_valid, allow_empty=True)
            self._check_tokens(stage5, 221, lidar_valid, allow_empty=True)
            lidar_counts = [len(x) + len(y) for x, y in zip(stage3, stage5, strict=True)]
            if any(present and count == 0 for present, count in zip(lidar_valid, lidar_counts, strict=True)):
                raise ValueError("LiDAR validity flags and token levels disagree")
            token_counts.append(lidar_counts)
        else:
            stage3 = stage5 = None
            lidar_counts = []

        if mode is None:
            mode = ("ordinary" if sum(self._padded_tokens(counts) for counts in token_counts)
                    <= self.profile["ordinary_tokens"] else "recompute")

        if self.rgb is not None:
            rgb = self._readout(self.rgb, rgb_counts,
                lambda indices: [rgb_frames[i] for i in indices],
                lambda _indices, frames: self.rgb.project_frames(
                    [frame.to(device=device, dtype=torch.float32) for frame in frames]), mode)
            rgb = self.rgb_norm(rgb.reshape(b, t, 128))
            rgb = self.rgb_branch_dropout(rgb.transpose(1, 2)).transpose(1, 2) * flags[..., 1:2]
            descriptors.append(rgb)

        if self.lidar is not None:
            lidar = self._readout(self.lidar, lidar_counts,
                lambda indices: [value for i in indices for value in (stage3[i], stage5[i])],
                lambda _indices, values: self._project_lidar(values, device), mode)
            lidar = self.lidar_norm(lidar.reshape(b, t, 128)) * flags[..., lidar_index:lidar_index + 1]
            descriptors.append(lidar)

        fused = self.fusion(torch.cat((*descriptors, flags), -1))
        encoded = self.temporal(fused, valid)
        features = self.final_norm(encoded)
        logits = self.head(features).masked_fill(~valid[..., None], 0.)
        return (logits, features) if return_features else logits


def build_model(profile: dict, arm: str = "g-rgb-utonia",
                temporal: str = "bilstm-96") -> E005Model:
    """Construct an E005 arm; caller loads weights and sets eval mode."""
    return E005Model(profile, arm=arm, temporal=temporal)


def collate_tracks(samples: list[dict]) -> dict[str, object]:
    """Pad tracks and flatten whichever cached spatial branches their arm uses."""
    if not samples:
        raise ValueError("Cannot collate an empty track batch")
    required = {"geometry", "flags"}
    if any(not required.issubset(sample) for sample in samples):
        raise ValueError(f"Each sample must provide {sorted(required)}")
    optional = {"rgb_frames", "lidar_levels"}
    present_optional = set(samples[0]) & optional
    if any((set(sample) & optional) != present_optional for sample in samples):
        raise ValueError("All samples in a batch must use the same optional spatial branches")
    lengths = torch.tensor([len(sample["geometry"]) for sample in samples], dtype=torch.int64)
    if (lengths <= 0).any():
        raise ValueError("Tracks must be nonempty")
    for sample, length in zip(samples, lengths.tolist(), strict=True):
        if sample["geometry"].shape != (length, 20) or sample["flags"].ndim != 2 or sample["flags"].shape[0] != length:
            raise ValueError("Geometry/flags do not match track length")
        if "rgb_frames" in present_optional and len(sample["rgb_frames"]) != length:
            raise ValueError("RGB token frames do not match track length")
        if "lidar_levels" in present_optional:
            if len(sample["lidar_levels"]) != 2 or any(len(level) != length for level in sample["lidar_levels"]):
                raise ValueError("LiDAR token levels do not match track length")
    flag_widths = {sample["flags"].shape[1] for sample in samples}
    if len(flag_widths) != 1:
        raise ValueError("All samples in a batch must use the same arm flags")

    t = int(lengths.max())
    batch = {
        "geometry": pad_sequence([sample["geometry"].float() for sample in samples], batch_first=True),
        "flags": pad_sequence([sample["flags"].float() for sample in samples], batch_first=True),
        "lengths": lengths,
        "padding_mask": torch.arange(t)[None, :] >= lengths[:, None],
    }
    has_targets = ["targets" in sample for sample in samples]
    if any(has_targets) and not all(has_targets):
        raise ValueError("Targets must be present for every sample or none")
    if all(has_targets):
        if any(sample["targets"].shape != (length,) for sample, length in zip(samples, lengths.tolist(), strict=True)):
            raise ValueError("Targets do not match track lengths")
        batch["targets"] = pad_sequence([sample["targets"].long() for sample in samples],
                                        batch_first=True, padding_value=-100)
    has_valid = ["gt_valid" in sample for sample in samples]
    if any(has_valid) and not all(has_valid):
        raise ValueError("Ground-truth validity must be present for every sample or none")
    if all(has_valid):
        if any(sample["gt_valid"].shape != (length,) for sample, length in zip(samples, lengths.tolist(), strict=True)):
            raise ValueError("Ground-truth validity does not match track lengths")
        batch["gt_valid"] = pad_sequence([sample["gt_valid"].bool() for sample in samples],
                                         batch_first=True, padding_value=False)

    if "rgb_frames" in present_optional:
        rgb_dtype = next((frame.dtype for sample in samples for frame in sample["rgb_frames"]), torch.float16)
        empty_rgb = torch.zeros((0, 772), dtype=rgb_dtype)
        batch["rgb_frames"] = [frame for sample, length in zip(samples, lengths.tolist(), strict=True)
                               for frame in sample["rgb_frames"] + [empty_rgb] * (t - length)]
    if "lidar_levels" in present_optional:
        dtype3 = next((frame.dtype for sample in samples for frame in sample["lidar_levels"][0]), torch.float16)
        dtype5 = next((frame.dtype for sample in samples for frame in sample["lidar_levels"][1]), torch.float16)
        empty3 = torch.zeros((0, 77), dtype=dtype3)
        empty5 = torch.zeros((0, 221), dtype=dtype5)
        batch["lidar_levels"] = tuple([
            frame for sample, length in zip(samples, lengths.tolist(), strict=True)
            for frame in sample["lidar_levels"][level] + [empty3 if level == 0 else empty5] * (t - length)
        ] for level in range(2))

    for source, target in (("locator", "locators"), ("archive", "archives"),
                           ("prediction_metadata", "prediction_metadata"), ("metadata", "metadata")):
        if any(source in sample for sample in samples):
            batch[target] = [sample.get(source) for sample in samples]
    return batch
