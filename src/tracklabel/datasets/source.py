"""Read prepared source labels and cached spatial features for training.

The feature arrays are memory-mapped in place and are not copied or rewritten.
"""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
import threading
from pathlib import Path
import tomllib

import numpy as np

from ..features import bbox_inputs, normalize, physical_features, relative_xyz, rgb_tokens


_FORMAT = "spatial-features-v1"
_CLASSES = ("MOVING", "STOPPED", "WAITING_TO_CROSS", "CROSSING")
_MAPPING = {
    "road-waymo": {"Mov": 0, "MovAway": 0, "MovTow": 0, "Stop": 1,
                   "Wait2X": 2, "Xing": 3, "XingFmLft": 3, "XingFmRht": 3},
    "loki": {"Moving": 0, "Stopped": 1, "Waiting to cross": 2, "Crossing the road": 3},
}
_ARRAYS = {
    "rgb_features": ("<f2", (256, 768)), "rgb_boxes": ("<f4", (4,)),
    "stage3_features": ("<f2", (72,)), "stage3_coords": ("<f4", (3,)),
    "stage5_features": ("<f2", (216,)), "stage5_coords": ("<f4", (3,)),
    "stage3_indices": ("<u4", ()), "stage5_indices": ("<u4", ()),
}
_BBOX_FIELDS = ("bbox_features", "bbox_valid", "bbox_velocity_valid", "bbox_source",
                "loki_2d", "road_2d", "waymo_2d", "image_size")
_EMPTY_RGB = np.zeros((0, 772), dtype=np.float16)
_EMPTY_STAGE3 = np.zeros((0, 77), dtype=np.float16)
_EMPTY_STAGE5 = np.zeros((0, 221), dtype=np.float16)


def source_paths(paths_file, source):
    """Return `(cache, collection, setup, bbox)` Paths from paper paths.toml."""
    paths_file = Path(paths_file).resolve()
    if source == "joint":
        return {name: source_paths(paths_file, name) for name in ("road-waymo", "loki")}
    if source not in ("road-waymo", "loki"):
        raise ValueError(f"Unknown source: {source}")
    with paths_file.open("rb") as stream:
        config = tomllib.load(stream)
    row = config.get(source)
    if not isinstance(row, dict):
        raise ValueError(f"Missing [{source}] source paths in {paths_file}")
    required = ("cache", "collection", "setup", "bbox")
    resolved = {}
    for key in required:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"Missing [{source}].{key} in {paths_file}")
        path = Path(value).expanduser()
        resolved[key] = (paths_file.parent / path).resolve() if not path.is_absolute() else path.resolve()
        if not resolved[key].exists():
            raise FileNotFoundError(f"[{source}].{key}: {resolved[key]}")
    return tuple(resolved[key] for key in required)


def _checksum(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_times(metadata):
    return metadata.get("source_time_us", metadata["source_frames"])


def _load_npz(path: Path, expected_sha: str):
    """Verify compressed per-track lineage while reading its bytes only once."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"Frozen track archive changed: {path.name}")
    with np.load(BytesIO(raw), allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
        arrays = {key: saved[key] for key in saved.files if key != "metadata"}
    return metadata, arrays


def _targets(metadata, dataset, verified_overrides):
    identity = json.loads(metadata["track_locator"])
    overrides = {(row["clip"], row["tube_uid"], row["timestamp"]): row
                 for row in verified_overrides}
    result = np.full(len(metadata["native_annotations"]), -100, dtype=np.int64)
    times = _source_times(metadata)
    for index, (annotations, time_us) in enumerate(zip(metadata["native_annotations"], times, strict=True)):
        if dataset == "road-waymo":
            road = annotations.get("road")
            actions = road["actions"] if road else []
            override = overrides.get((identity["clip"], identity["tube_uid"], time_us))
            if override is not None:
                if (road is None or sorted(actions) != sorted(override["actions"])
                        or sorted(road["annotation_ids"]) != sorted(override["annotation_ids"])
                        or road["annotation"].get("tube_uid") != identity["tube_uid"]):
                    raise ValueError("Saved ROAD override source/scope mismatch")
                result[index] = override["target"]
                continue
        elif dataset == "loki":
            action = annotations.get("label3d", {}).get("intended_actions")
            actions = [action] if action else []
        else:
            raise ValueError(f"Unsupported source dataset: {dataset}")
        if not isinstance(actions, list) or any(not isinstance(action, str) for action in actions):
            raise ValueError("Native actions must be a list of strings")
        states = {_MAPPING[dataset][action] for action in actions if action in _MAPPING[dataset]}
        if states == {0, 3}:
            result[index] = 3
        elif len(states) > 1:
            raise ValueError(f"Unresolved mapped-state conflict: {actions}")
        elif states:
            result[index] = next(iter(states))
    return result, result != -100


def _valid_pose(value):
    pose = np.asarray(value, dtype=np.float64)
    return (pose.shape == (4, 4) and np.isfinite(pose).all()
            and np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8)
            and np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-6)
            and np.linalg.norm(pose[:2, 0]) > 1e-8)


class _SpatialCache:
    """Validated read-only mmap view of the spatial feature cache."""

    def __init__(self, root: Path, dataset: str, setup_path: Path, collection_manifest_sha: str,
                 *, allow_bounded=False):
        self.root = root.resolve()
        manifest_path = self.root / "manifest.json"
        self.manifest_sha256 = _checksum(manifest_path)
        self.record = json.loads(manifest_path.read_text())
        status = self.record.get("status")
        self.bounded = status == "bounded-native-check"
        if self.record.get("format") != _FORMAT or (status != "complete" and not (allow_bounded and self.bounded)):
            raise ValueError("Expected a complete spatial feature cache. Use --smoke for a bounded cache.")
        population = self.record.get("population", {})
        expected = (dataset, _checksum(setup_path), collection_manifest_sha)
        actual = (population.get("dataset"), population.get("setup_sha256"), population.get("manifest_sha256"))
        if actual != expected:
            raise ValueError(f"Spatial feature cache does not match the source setup/collection: {actual}")
        if set(self.record.get("arrays", {})) != set(_ARRAYS):
            raise ValueError("Spatial feature array inventory mismatch")
        track_path = self.root / "tracks.json"
        if _checksum(track_path) != self.record.get("tracks_sha256"):
            raise ValueError("Spatial feature track-list checksum mismatch")
        tracks_record = json.loads(track_path.read_text())
        if tracks_record.get("format") != _FORMAT or tracks_record.get("population") != population:
            raise ValueError("Spatial feature track-list provenance mismatch")
        rows = tracks_record.get("tracks", [])
        self.tracks = {row["locator"]: row for row in rows}
        if len(self.tracks) != len(rows):
            raise ValueError("Duplicate spatial feature track locator")
        for name, (dtype, tail) in _ARRAYS.items():
            spec = self.record["arrays"][name]
            path = self.root / "arrays" / f"{name}.bin"
            shape = spec.get("shape", [])
            if (not shape or shape[0] < 0 or spec.get("dtype") != dtype
                    or tuple(shape[1:]) != tail
                    or spec.get("bytes") != int(np.prod(shape)) * np.dtype(dtype).itemsize
                    or not path.is_file() or path.stat().st_size != spec["bytes"]):
                raise ValueError(f"Spatial feature array shape/size mismatch: {name}")
        self._maps = {}
        self._scenes = {}
        self._lock = threading.RLock()

    def _map(self, name):
        with self._lock:
            if name not in self._maps:
                spec = self.record["arrays"][name]
                self._maps[name] = (np.memmap(
                    self.root / "arrays" / f"{name}.bin", mode="r",
                    dtype=spec["dtype"], shape=tuple(spec["shape"])) if spec["shape"][0]
                    else np.empty(spec["shape"], dtype=spec["dtype"]))
            return self._maps[name]

    def _scene(self, group):
        with self._lock:
            if group not in self._scenes:
                spec = self.record.get("scenes", {}).get(group)
                if spec is None:
                    raise KeyError(f"Spatial feature cache has no source group {group}")
                relative = Path(spec["path"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe spatial feature scene manifest path")
                path = self.root / relative
                if _checksum(path) != spec["sha256"]:
                    raise ValueError(f"Spatial feature scene manifest changed: {group}")
                scene = json.loads(path.read_text())
                if scene.get("format") != _FORMAT or scene.get("group") != group:
                    raise ValueError("Spatial feature scene identity mismatch")
                self._scenes[group] = scene
            return self._scenes[group]

    def _frame(self, locator, slot):
        track = self.tracks.get(locator)
        if track is None:
            raise KeyError(f"Spatial feature cache does not contain {locator}")
        if type(slot) is not int or not 0 <= slot < track["slots"]:
            raise ValueError("Slot outside spatial feature track")
        key = track["source_keys"][slot]
        if key is None:
            return None
        return self._scene(track["group"])["frames"].get(str(key))

    def rgb_frame(self, locator, slot):
        frame = self._frame(locator, slot)
        row = frame["rgb"].get(locator) if frame is not None else None
        if row is None:
            return _EMPTY_RGB
        row = int(row)
        if not 0 <= row < self.record["arrays"]["rgb_features"]["shape"][0]:
            raise ValueError("RGB row outside spatial feature cache")
        return rgb_tokens(np.asarray(self._map("rgb_features")[row]),
                          np.asarray(self._map("rgb_boxes")[row]))

    def lidar_frame(self, locator, slot):
        frame = self._frame(locator, slot)
        target = frame["targets"].get(locator) if frame is not None else None
        lidar = frame.get("lidar") if frame is not None else None
        if target is None or lidar is None:
            return _EMPTY_STAGE3, _EMPTY_STAGE5
        world = np.asarray(lidar["world_from_native"], dtype=np.float64)
        box = np.asarray(target["box"], dtype=np.float64)
        anchor = np.asarray(target["anchor"], dtype=np.float64)
        if (box.shape != (7,) or anchor.shape != (4, 4) or world.shape != (4, 4)
                or not _valid_pose(anchor) or not _valid_pose(world)):
            raise ValueError("Invalid LiDAR pose or target cuboid")
        outputs = []
        for level, feature_name, coord_name, index_name, width in (
                ("stage3", "stage3_features", "stage3_coords", "stage3_indices", 72),
                ("stage5", "stage5_features", "stage5_coords", "stage5_indices", 216)):
            offset, count = target[f"{level}_indices"]
            total = self.record["arrays"][index_name]["shape"][0]
            if (type(offset) is not int or type(count) is not int or offset < 0
                    or count < 0 or offset + count > total):
                raise ValueError("Target index range outside spatial feature cache")
            indices = np.asarray(self._map(index_name)[offset:offset + count], dtype=np.int64)
            start, rows = int(lidar[f"{level}_start"]), int(lidar[f"{level}_count"])
            if (start < 0 or rows < 0 or start + rows > self.record["arrays"][feature_name]["shape"][0]
                    or (indices < 0).any() or (indices >= rows).any()
                    or (np.diff(indices) <= 0).any()):
                raise ValueError("Target selection outside sweep rows")
            selected = start + indices
            features = np.asarray(self._map(feature_name)[selected])
            coords = np.asarray(self._map(coord_name)[selected])
            if features.shape != (count, width) or coords.shape != (count, 3):
                raise ValueError("LiDAR feature/coordinate mismatch")
            outputs.append(_source_lidar_tokens(features, coords, box, world, anchor))
        return tuple(outputs)

    def close(self):
        with self._lock:
            for value in self._maps.values():
                if isinstance(value, np.memmap):
                    value._mmap.close()
            self._maps.clear()


def _source_lidar_tokens(features, coords, box, world_from_native, anchor):
    """Add relative position, distance and inside-source-cuboid cues."""
    from ..features import relative_xyz

    if features.ndim != 2 or coords.shape != (len(features), 3):
        raise ValueError("LiDAR features and native coordinates differ")
    if not len(features):
        return _EMPTY_STAGE3 if features.shape[1] == 72 else _EMPTY_STAGE5
    center, size, yaw = box[:3], box[3:6], float(box[6])
    relative = relative_xyz(coords, center, world_from_native, anchor)
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    inside = (np.abs((coords - center) @ rotation) <= size / 2 + 1e-6).all(axis=1)
    cues = np.column_stack((relative / 20., (relative[:, 0] ** 2 + relative[:, 1] ** 2) / 400., inside))
    if not np.isfinite(cues).all():
        raise ValueError("Invalid LiDAR spatial cues")
    return np.concatenate((features, cues.astype(np.float32)), axis=1).astype(np.float16)


class SourceTracks:
    """Prepared splits and labels with boxes and cached RGB/Tiny-Utonia features.

    `normalization` can be replaced after construction (for joint training); each
    item reads its current baseline and bbox statistics. The input files stay
    read-only and large feature arrays are memory-mapped on demand.
    """

    def __init__(self, cache_root, collection, setup, bbox, split,
                 arm="g-rgb-utonia", normalization=None, *, allow_bounded=False):
        self.cache_root = Path(cache_root).resolve()
        self.collection = Path(collection).resolve()
        self.setup_path = Path(setup).resolve()
        self.bbox_root = Path(bbox).resolve()
        self.dataset = None
        if split not in ("training", "validation"):
            raise ValueError("Source training supports the prepared training/validation splits")
        if arm not in ("g", "g-rgb", "g-utonia", "g-rgb-utonia"):
            raise ValueError(f"Unsupported model input arm: {arm}")
        self.split, self.arm = split, arm
        self._closed = False

        self.setup = json.loads(self.setup_path.read_text())
        if (self.setup.get("schema_version") != 1 or self.setup.get("stage") != "native-tracks-v1"
                or self.setup.get("status") != "complete"):
            raise ValueError("Expected a complete prepared source setup")
        self.dataset = self.setup.get("dataset")
        if self.dataset not in _MAPPING:
            raise ValueError(f"Unsupported source dataset: {self.dataset}")
        collection_manifest = self.collection / "manifest.json"
        collection_sha = _checksum(collection_manifest)
        if collection_sha != self.setup["collection"]["manifest_sha256"]:
            raise ValueError("Source setup/collection manifest mismatch")
        self.collection_manifest_sha256 = collection_sha

        self.bbox_record = json.loads((self.bbox_root / "manifest.json").read_text())
        if (self.bbox_record.get("schema_version") != 1 or self.bbox_record.get("stage") != "native-boxes-v1"
                or self.bbox_record.get("status") != "complete"
                or self.bbox_record["collection"]["manifest_sha256"] != collection_sha
                or self.bbox_record["setup"]["sha256"] != _checksum(self.setup_path)
                or self.bbox_record["baseline_normalization"] != self.setup["normalization"]["K+T+R"]):
            raise ValueError("Box features do not match the prepared source setup/collection")
        if self.bbox_record.get("policy", {}).get("baseline") != "K+T+R":
            raise ValueError("Unsupported box geometry policy")
        self.normalization = normalization or {
            "baseline": self.setup["normalization"]["K+T+R"],
            "bbox": self.bbox_record["normalization"],
        }

        # Retain exact eligible setup order and check it against both extensions.
        eligible = [entry for entry in self.setup["tracks"] if not entry["exclusions"]]
        if any(self.setup["groups"].get(entry["group"]) != entry["split"] for entry in eligible):
            raise ValueError("Prepared source group/split assignment mismatch")
        bbox_entries = {entry["locator"]: entry for entry in self.bbox_record["tracks"]}
        if len(bbox_entries) != len(self.bbox_record["tracks"]):
            raise ValueError("Duplicate box feature track locator")
        self.cache = _SpatialCache(self.cache_root, self.dataset, self.setup_path, collection_sha,
                                allow_bounded=allow_bounded)
        self._cache_sha_by_locator = {}
        cached = self.cache.tracks
        if set(bbox_entries) != {entry["locator"] for entry in eligible}:
            self.cache.close()
            raise ValueError("Box features changed the eligible source population")
        expected_train_val = [entry for entry in eligible if entry["split"] in ("training", "validation")]
        if self.cache.bounded:
            groups = self.cache.record["scenes"]
            expected_train_val = [entry for entry in expected_train_val if entry["group"] in groups]
        if {entry["locator"] for entry in expected_train_val} != set(cached):
            self.cache.close()
            raise ValueError("Spatial feature cache population differs from the prepared source splits")
        for entry in expected_train_val:
            locator = entry["locator"]
            box_entry, cache_entry = bbox_entries.get(locator), cached[locator]
            if (box_entry is None or box_entry["archive"] != entry["archive"]
                    or box_entry["split"] != entry["split"]):
                self.cache.close()
                raise ValueError("Box features changed source track membership or order")
            if (cache_entry["archive"], cache_entry["group"], cache_entry["split"], cache_entry["slots"]
                    ) != (entry["archive"], entry["group"], entry["split"], entry["slots"]):
                self.cache.close()
                raise ValueError("Spatial feature track reference differs from source setup")
            if cache_entry["sha256"] != box_entry["source_track_sha256"]:
                self.cache.close()
                raise ValueError("Spatial feature cache and box features reference different source tracks")
            self._cache_sha_by_locator[locator] = cache_entry["sha256"]
        self.entries = [entry for entry in expected_train_val if entry["split"] == split]
        self._bbox_entries = bbox_entries
        if not self.entries:
            self.cache.close()
            raise ValueError(f"No prepared {split} source tracks")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        import torch

        if self._closed:
            raise RuntimeError("SourceTracks is closed")
        entry = self.entries[index]
        locator = entry["locator"]
        bbox_entry = self._bbox_entries[locator]
        archive = self.collection / "tracks" / entry["archive"]
        if archive.parent != (self.collection / "tracks") or archive.name != entry["archive"]:
            raise ValueError("Unsafe prepared source archive path")
        metadata, arrays = _load_npz(archive, bbox_entry["source_track_sha256"])
        if metadata.get("track_locator") != locator:
            raise ValueError("Source setup/archive identity mismatch")
        n = len(metadata["source_frames"])
        targets, gt_valid = _targets(metadata, self.dataset, self.setup["native_audit"]["verified_overrides"])
        if len(targets) != n or len(targets) != entry["slots"] or not gt_valid.any():
            raise ValueError("Unexpected source track length or missing accepted labels")
        values, masks = physical_features(arrays, "K+T+R")
        geometry = normalize(values, masks, self.normalization["baseline"])

        bbox_path = self.bbox_root / "tracks" / entry["archive"]
        if bbox_path.parent != (self.bbox_root / "tracks"):
            raise ValueError("Unsafe box feature archive path")
        bbox_arrays = _load_bbox(bbox_path, metadata, bbox_entry["source_track_sha256"], bbox_entry["bbox_sha256"])
        geometry = np.concatenate((geometry, bbox_inputs(bbox_arrays, self.normalization["bbox"])), axis=1)
        if geometry.shape != (n, 20):
            raise ValueError("Expected the prepared 20-column box geometry")
        geometry_tensor = torch.from_numpy(geometry)
        geometry_valid = geometry_tensor[:, [8, 9, 10, 11, 18, 19]].bool().any(-1)
        flags = [geometry_valid]
        source_flags = {}
        sample = {
            "geometry": geometry_tensor,
            "targets": torch.from_numpy(targets),
            "gt_valid": torch.from_numpy(gt_valid),
            "locator": locator,
            "archive": str(archive),
        }
        if "rgb" in self.arm:
            rgb_frames = [torch.from_numpy(self.cache.rgb_frame(locator, slot)) for slot in range(n)]
            rgb_valid = torch.tensor([len(frame) > 0 for frame in rgb_frames], dtype=torch.bool)
            sample["rgb_frames"] = rgb_frames
            source_flags["rgb_valid"] = rgb_valid.numpy()
            flags.append(rgb_valid)
        if "utonia" in self.arm:
            levels = [self.cache.lidar_frame(locator, slot) for slot in range(n)]
            stage3 = [torch.from_numpy(pair[0]) for pair in levels]
            stage5 = [torch.from_numpy(pair[1]) for pair in levels]
            lidar_valid = torch.tensor([len(a) + len(b) > 0 for a, b in zip(stage3, stage5, strict=True)], dtype=torch.bool)
            sample["lidar_levels"] = (stage3, stage5)
            source_flags["lidar_valid"] = lidar_valid.numpy()
            flags.append(lidar_valid)
        sample["flags"] = torch.stack(flags, -1).float()
        sample["prediction_metadata"] = {"group": entry["group"], "source_flags": source_flags}
        return sample

    def close(self):
        if not self._closed:
            self.cache.close()
            self._closed = True


def _load_bbox(path: Path, metadata, track_sha256, bbox_sha256):
    """Validate the source-track reference and aligned box arrays."""
    expected_times = _source_times(metadata)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != bbox_sha256:
        raise ValueError(f"Frozen bbox archive changed: {path.name}")
    with np.load(BytesIO(raw), allow_pickle=False) as saved:
        reference = json.loads(str(saved["metadata"]))
        arrays = {key: saved[key] for key in saved.files if key != "metadata"}
    expected = {"track_locator": metadata["track_locator"], "source_frames": metadata["source_frames"],
                "source_time_us": expected_times, "track_sha256": track_sha256}
    if any(reference.get(key) != value for key, value in expected.items()):
        raise ValueError("Box feature/source track reference mismatch")
    if set(arrays) != set(_BBOX_FIELDS):
        raise ValueError("Unexpected box feature field set")
    n = len(metadata["source_frames"])
    for key in ("bbox_valid", "bbox_velocity_valid", "loki_2d", "road_2d", "waymo_2d"):
        if arrays[key].shape != (n,) or arrays[key].dtype != np.bool_:
            raise ValueError(f"Invalid box feature {key}")
    values, source, sizes = arrays["bbox_features"], arrays["bbox_source"], arrays["image_size"]
    if (values.shape != (n, 6) or values.dtype != np.float64 or source.shape != (n,)
            or source.dtype != np.uint8 or not np.isin(source, (0, 1, 2, 3)).all()):
        raise ValueError("Invalid box feature/source shape")
    if sizes.shape != (n, 2) or sizes.dtype != np.int64:
        raise ValueError("Invalid box image size")
    valid, velocity = arrays["bbox_valid"], arrays["bbox_velocity_valid"]
    if (velocity & ~valid).any() or (valid & ((source == 0) | (sizes <= 0).any(axis=1))).any():
        raise ValueError("Invalid box feature mask dependencies")
    if (values[valid, 2:4] <= 0).any():
        raise ValueError("Invalid box dimensions")
    for first, last, mask in ((0, 4, valid), (4, 6, velocity)):
        if not np.isfinite(values[mask, first:last]).all() or not np.isnan(values[~mask, first:last]).all():
            raise ValueError("Invalid box feature missingness")
    for key in ("loki_2d", "road_2d", "waymo_2d"):
        present = np.array([bool(row.get(key, False)) for row in metadata["availability"]])
        if not np.array_equal(arrays[key], present):
            raise ValueError("Native box-presence mismatch")
    for index, timestamp in enumerate(expected_times):
        if timestamp is None and (valid[index] or source[index] != 0):
            raise ValueError("Box at missing source frame")
        if velocity[index] and not any(
                0 <= neighbor < n and valid[neighbor] and source[neighbor] == source[index]
                for neighbor in (index - 1, index + 1)):
            raise ValueError("Box velocity bridges a gap or source change")
    return arrays
