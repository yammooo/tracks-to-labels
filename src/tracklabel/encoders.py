"""Pinned frozen encoders used by the paper's Euro-PVI inference replay."""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np

from .features import voxel_sample


DINO_REVISION = "6876159a11b4df116f30f667f8c9888617df0751"
DINO_PTH_SHA256 = "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"
UTONIA_REVISION = "de1f9deef4ee65e508d74347f8d0eb848d878abb"
TINY_REVISION = "9457f025e36c7001ee962a542f0d27a5b600e1e7"
TINY_SHA256 = "e49a1944403d4ec3df459537fb7d5b132326736d0ebdb7c5a74868f3fa50d137"


def _checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_code(path, revision):
    path = Path(path).resolve()
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(["git", "-C", str(path), "diff", "HEAD"])
    if actual != revision or changes:
        raise ValueError(f"Unpinned or modified pretrained source: {path}")
    return path


class ImageEncoder:
    """Official DINOv3 ViT-B/16 checkpoint adapter; `code` is its source checkout."""

    def __init__(self, code, checkpoint, device="cuda"):
        import torch

        code = _verify_code(code, DINO_REVISION)
        if Path(checkpoint).suffix != ".pth" or _checksum(checkpoint) != DINO_PTH_SHA256:
            raise ValueError("Expected the pinned official DINOv3 ViT-B/16 .pth checkpoint")
        sys.path.insert(0, str(code))
        factory = importlib.import_module("dinov3.hub.backbones").dinov3_vitb16
        self.model = factory(pretrained=True, weights=str(Path(checkpoint).resolve()))
        self.device = torch.device(device)
        self.model.requires_grad_(False).eval().to(self.device)

    def descriptors(self, crops, *, patches=False):
        import torch

        enabled = self.device.type == "cuda"
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=enabled):
            output = self.model.forward_features(crops.to(self.device))
            cls = output["x_norm_clstoken"]
            if cls.shape != (len(crops), 768) or not torch.isfinite(cls).all():
                raise ValueError("Nonfinite or invalid DINO CLS features")
            cls = cls.float().cpu().numpy()
            if not patches:
                return cls
            tokens = output["x_norm_patchtokens"]
            if crops.shape[2:] != (256, 256) or tokens.shape != (len(crops), 256, 768) or not torch.isfinite(tokens).all():
                raise ValueError("Expected finite 16x16 DINO patch tokens from 256x256 crops")
            return cls, tokens.float().cpu().numpy().reshape(-1, 16, 16, 768)

    def __call__(self, crops):
        return self.descriptors(crops)


class TinyUtoniaEncoder:
    """Pinned Tiny-Utonia PTv3; returns stage-3/5 features and native coordinates."""

    def __init__(self, code, checkpoint, device="cuda"):
        import torch

        self.code = _verify_code(code, UTONIA_REVISION)
        if _checksum(checkpoint) != TINY_SHA256:
            raise ValueError("Tiny-Utonia checkpoint SHA-256 mismatch")
        package = types.ModuleType("utonia")
        package.__path__ = [str(self.code / "utonia")]
        sys.modules["utonia"] = package
        author = importlib.import_module("utonia.model")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = dict(saved["config"])
        if (tuple(config["enc_channels"]) != (18, 36, 72, 144, 216)
                or tuple(config["enc_depths"]) != (2, 2, 2, 6, 2)
                or tuple(config["stride"]) != (2, 2, 2, 2)):
            raise ValueError("Unexpected Tiny-Utonia architecture")
        config["shuffle_orders"] = False
        self.model = author.PointTransformerV3(**config)
        self.model.load_state_dict(saved["state_dict"], strict=True)
        del saved
        self.device = torch.device(device)
        self.model.requires_grad_(False).eval().to(self.device)
        for module in self.model.modules():
            if hasattr(module, "shuffle_orders"):
                module.shuffle_orders = False
        self.calls = 0
        self.seconds = 0.

    def stages(self, native_points, *, grid_origin=None):
        import torch

        points = np.asarray(native_points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
            raise ValueError("Expected finite full-sweep XYZ+strength points")
        if not len(points):
            return ((np.zeros((0, 72), np.float16), np.zeros((0, 3), np.float32)),
                    (np.zeros((0, 216), np.float16), np.zeros((0, 3), np.float32)))
        started = time.perf_counter()
        scaled = points.copy()
        scaled[:, :3] *= .2
        selected, _, grid = voxel_sample(scaled, grid_size=.01, grid_origin=grid_origin)
        coord = torch.from_numpy(scaled[selected, :3]).to(self.device)
        zeros = torch.zeros_like(coord)
        data = {"coord": coord, "grid_coord": torch.from_numpy(grid).int().to(self.device),
                "feat": torch.cat((coord, zeros, zeros), dim=1),
                "offset": torch.tensor([len(selected)], device=self.device)}
        with torch.inference_mode():
            point = self.model(data)
        hierarchy = [point]
        while "pooling_parent" in hierarchy[-1]:
            hierarchy.append(hierarchy[-1]["pooling_parent"])
        hierarchy.reverse()
        if len(hierarchy) != 5:
            raise ValueError("Expected five Tiny-Utonia levels")
        result = []
        for level, width in ((2, 72), (4, 216)):
            feature = hierarchy[level]["feat"].float().cpu().numpy()
            coords = hierarchy[level]["coord"].float().cpu().numpy() * 5.
            if feature.shape != (len(coords), width) or not np.isfinite(feature).all() or not np.isfinite(coords).all():
                raise ValueError("Invalid Tiny-Utonia spatial output")
            result.append((feature.astype(np.float16), coords.astype(np.float32)))
        self.calls += 1
        self.seconds += time.perf_counter() - started
        return tuple(result)
