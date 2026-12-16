"""Shared spatial feature writer and native LOKI extraction."""

from collections import defaultdict
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from tracklabel.native_source.data.preparation import checksum, valid_pose
from tracklabel.native_source.data.extraction import isolated_extraction
from tracklabel.native_source.catalog import FeatureCatalog
from tracklabel.features import normalized_crop, relative_xyz, square_crop, rgb_crop_box
from tracklabel.native_source.inspection.native_features import native_camera, native_scene
from tracklabel.encoders import (DINO_PTH_SHA256, DINO_REVISION, ImageEncoder, TINY_SHA256,
                                 TINY_REVISION, TinyUtoniaEncoder, UTONIA_REVISION)


FORMAT = "e005-loki-spatial-v1"
DINO_BATCH = 8
ARRAYS = {
    "rgb_features": ("<f2", (256, 768)),
    "rgb_boxes": ("<f4", (4,)),
    "stage3_features": ("<f2", (72,)),
    "stage3_coords": ("<f4", (3,)),
    "stage5_features": ("<f2", (216,)),
    "stage5_coords": ("<f4", (3,)),
    "stage3_indices": ("<u4", ()),
    "stage5_indices": ("<u4", ()),
}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, separators=(",", ":"), allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def load_configuration(probe):
    probe = Path(probe).resolve()
    record = json.loads((probe / "probe.json").read_text())
    if record.get("status") != "complete":
        raise ValueError("A completed native source-input record is required")
    config = dict(record["config"])
    dino = Path(config["dino_weights"])
    if dino.suffix != ".pth" or checksum(dino) != DINO_PTH_SHA256:
        raise ValueError("Expected the pinned DINOv3 ViT-B/16 .pth checkpoint")
    config["rgb_checkpoint_sha256"] = DINO_PTH_SHA256
    return config, probe / "loki-transform.json"


class E005Writer:
    """Append unique scene/frame tokens to global files; publish manifests last."""

    def __init__(self, root, min_free_bytes):
        self.root = Path(root)
        self.min_free_bytes = min_free_bytes
        self.arrays_root = self.root / "arrays"
        self.arrays_root.mkdir()
        self.streams = {name: (self.arrays_root / f"{name}.bin").open("xb") for name in ARRAYS}
        self.hashes = {name: hashlib.sha256() for name in ARRAYS}
        self.rows = {name: 0 for name in ARRAYS}
        self.byte_counts = {name: 0 for name in ARRAYS}
        self.scenes = {}
        self.summaries = {"rgb_crops": 0, "stage3_tokens": 0, "stage5_tokens": 0,
                          "stage3_selection_rows": 0, "stage5_selection_rows": 0,
                          "rgb_candidates": 0, "point_sweeps": 0, "point_targets": 0}
        self.scene = None
        self.frames = None

    def begin_scene(self, group):
        if self.scene is not None or group in self.scenes:
            raise ValueError("Duplicate/nested E005 scene")
        self.scene = group
        self.frames = {}
        self.scene_start = dict(self.rows)
        self.summary_start = dict(self.summaries)

    def _append(self, name, value, *, check_space=True):
        dtype, tail = ARRAYS[name]
        array = np.asarray(value, dtype=dtype)
        expected = (array.shape[0], *tail)
        if array.shape != expected or not np.isfinite(array).all():
            raise ValueError(f"Invalid/nonfinite E005 {name}")
        if array.shape[0] == 0:
            return self.rows[name]
        raw = memoryview(np.ascontiguousarray(array)).cast("B")
        if check_space:
            free = shutil.disk_usage(self.root).free
            if free - len(raw) < self.min_free_bytes:
                raise OSError(f"E005 cache would cross {self.min_free_bytes} byte free-space floor")
        self.streams[name].write(raw)
        self.hashes[name].update(raw)
        self.rows[name] += array.shape[0]
        self.byte_counts[name] += len(raw)
        return self.rows[name] - array.shape[0]

    def add_rgb(self, key, locator, patches, box_crop):
        self.add_rgb_batch(key, [(locator, box_crop)], np.asarray(patches, dtype=np.float16)[None])

    def add_rgb_batch(self, key, items, patches):
        record = self.frames.setdefault(str(key), {"rgb": {}, "targets": {}})
        patches = np.asarray(patches, dtype=np.float16)
        if patches.shape != (len(items), 256, 768) or not np.isfinite(patches).all():
            raise ValueError("Invalid DINO patch features")
        if len({locator for locator, _ in items}) != len(items) or any(locator in record["rgb"] for locator, _ in items):
            raise ValueError("Duplicate cached RGB crop")
        boxes = np.asarray([box for _, box in items], dtype=np.float32)
        row = self._append("rgb_features", patches)
        box_row = self._append("rgb_boxes", boxes)
        if row != box_row:
            raise AssertionError("RGB feature/geometry rows diverged")
        for index, (locator, _) in enumerate(items):
            if locator in record["rgb"]:
                raise ValueError("Duplicate cached RGB crop")
            record["rgb"][locator] = row + index
        self.summaries["rgb_crops"] += len(items)

    def add_points(self, key, stage3, stage5, targets, world_from_native):
        record = self.frames.setdefault(str(key), {"rgb": {}, "targets": {}})
        if "lidar" in record:
            raise ValueError("Duplicate cached LiDAR sweep")
        start3 = self._append("stage3_features", stage3[0])
        coord_start3 = self._append("stage3_coords", stage3[1])
        start5 = self._append("stage5_features", stage5[0])
        coord_start5 = self._append("stage5_coords", stage5[1])
        if (start3, coord_start3, start5, coord_start5) != (start3, start3, start5, start5):
            raise AssertionError("LiDAR feature/coordinate rows diverged")
        record["lidar"] = {"world_from_native": np.asarray(world_from_native).tolist(),
            "stage3_start": start3, "stage3_count": len(stage3[0]),
            "stage5_start": start5, "stage5_count": len(stage5[0])}
        selected_targets = []
        for locator, target in sorted(targets.items()):
            raw3, raw5 = np.asarray(target["indices3"]), np.asarray(target["indices5"])
            if (len(stage3[0]) >= 2**32 or len(stage5[0]) >= 2**32
                    or raw3.ndim != 1 or raw5.ndim != 1
                    or (raw3 < 0).any() or (raw5 < 0).any()
                    or (raw3 >= 2**32).any() or (raw5 >= 2**32).any()):
                raise ValueError("E005 target selection outside uint32 row range")
            indices3 = raw3.astype(np.uint32)
            indices5 = raw5.astype(np.uint32)
            if ((indices3 >= len(stage3[0])).any() or (indices5 >= len(stage5[0])).any()
                    or (np.diff(indices3.astype(np.int64)) <= 0).any()
                    or (np.diff(indices5.astype(np.int64)) <= 0).any()):
                raise ValueError("Invalid per-target E005 selection")
            selected_targets.append((locator, target, indices3, indices5))
        free = shutil.disk_usage(self.root).free
        needed = 4 * sum(len(indices3) + len(indices5) for _, _, indices3, indices5 in selected_targets)
        if free - needed < self.min_free_bytes:
            raise OSError(f"E005 cache would cross {self.min_free_bytes} byte free-space floor")
        next_i3, next_i5 = self.rows["stage3_indices"], self.rows["stage5_indices"]
        for locator, target, indices3, indices5 in selected_targets:
            start_i3, start_i5 = next_i3, next_i5
            self._append("stage3_indices", indices3, check_space=False)
            self._append("stage5_indices", indices5, check_space=False)
            next_i3 += len(indices3)
            next_i5 += len(indices5)
            record["targets"][locator] = {"box": target["box"], "anchor": np.asarray(target["anchor"]).tolist(),
                "stage3_indices": [start_i3, len(indices3)], "stage5_indices": [start_i5, len(indices5)]}
            self.summaries["stage3_selection_rows"] += len(indices3)
            self.summaries["stage5_selection_rows"] += len(indices5)
        self.summaries["stage3_tokens"] += len(stage3[0])
        self.summaries["stage5_tokens"] += len(stage5[0])
        self.summaries["point_sweeps"] += 1
        self.summaries["point_targets"] += len(targets)

    def finish_scene(self, source_sha256):
        if self.scene is None:
            raise RuntimeError("No E005 scene is open")
        safe = Path(self.scene)
        if safe.name != self.scene or safe.name in (".", ".."):
            raise ValueError("Unsafe E005 scene ID")
        folder = self.root / "scenes" / safe
        folder.mkdir(parents=True)
        record = {"format": FORMAT, "group": self.scene, "source_stat_sha256": source_sha256,
                  "array_starts": self.scene_start, "array_rows": {k: self.rows[k] - self.scene_start[k] for k in ARRAYS},
                  "summary": {k: self.summaries[k] - self.summary_start[k] for k in self.summaries},
                  "frames": self.frames}
        atomic_json(folder / "manifest.json", record)
        self.scenes[self.scene] = {"path": f"scenes/{safe}/manifest.json", "sha256": checksum(folder / "manifest.json"),
                                   "frames": len(self.frames), "summary": record["summary"]}
        completed = self.scenes[self.scene]
        self.scene = self.frames = None
        return completed

    def finish(self):
        if self.scene is not None:
            raise RuntimeError("Open E005 scene at finish")
        for stream in self.streams.values():
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
        arrays = {}
        for name, (dtype, tail) in ARRAYS.items():
            digest = {"bytes": self.byte_counts[name], "sha256": self.hashes[name].hexdigest()}
            arrays[name] = {"dtype": dtype, "shape": [self.rows[name], *tail], **digest}
        payload_bytes = sum(spec["bytes"] for spec in arrays.values())
        return arrays, payload_bytes

    def close(self):
        for stream in self.streams.values():
            if not stream.closed:
                stream.close()



def _representative_groups(catalog):
    by_split = defaultdict(list)
    splits = {}
    for group in sorted({track["group"] for track in catalog.tracks.values()}):
        values = {track["split"] for track in catalog.tracks.values() if track["group"] == group}
        if len(values) != 1:
            raise ValueError("Frozen LOKI scenario crosses E001 splits")
        splits[group] = values.pop()
    frames = defaultdict(int)
    for group, _ in catalog.frames:
        frames[group] += 1
    for group, split in splits.items():
        by_split[split].append((frames[group], group))
    selected = []
    for rows in by_split.values():
        rows.sort()
        if rows:
            for index in sorted(set((len(rows) // 3, (2 * len(rows)) // 3))):
                selected.append(rows[index][1])
    return sorted(set(selected))


def _population(catalog, groups):
    tracks = [t for t in catalog.tracks.values() if t["group"] in groups]
    rgb_candidates = sum(k is not None for t in tracks for k in t["source_keys"])
    rgb_frames = defaultdict(list)
    for track in tracks:
        for slot, key in enumerate(track["source_keys"]):
            if key is not None:
                rgb_frames[track["group"], str(key)].append((track["locator"], slot, track["track_id"]))
    point_frames = {(group, key) for group, key in catalog.frames if group in groups}
    point_targets = sum(len(catalog.frames[group, key]) for group, key in catalog.frames if group in groups)
    return tracks, rgb_frames, point_frames, {"tracks": len(tracks), "slots": sum(t["slots"] for t in tracks),
        "rgb_candidates": rgb_candidates, "point_sweeps": len(point_frames), "point_targets": point_targets,
        "split_tracks": {split: sum(t["split"] == split for t in tracks) for split in ("training", "validation")}}


def _native_anchors(catalog, group, point_keys):
    participants = sorted({locator for key in point_keys for locator in catalog.frames[group, key]})
    first = {catalog.tracks[locator]["source_keys"][0] for locator in participants}
    if None in first:
        raise ValueError("E005 usable point track has no first native frame")
    reader = catalog.native_reader(group)
    records = reader.read_frames(group, first) if first else {}
    anchors = {locator: records[catalog.tracks[locator]["source_keys"][0]]["ego_pose"] for locator in participants}
    if any(not valid_pose(value) for value in anchors.values()):
        raise ValueError("E005 invalid LOKI anchor pose")
    return reader, anchors


def run(args):
    output = args.output.resolve()
    base = args.outputs_root.resolve() / "features"
    if not output.is_relative_to(base) or output == base:
        raise ValueError("Feature cache must be a fresh child of the workspace features directory")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite E005 output: {output}")
    if args.min_free_gb < 20 or not np.isfinite(args.min_free_gb):
        raise ValueError("E005 cache requires a free-space floor of at least 20 decimal GB")
    floor = int(args.min_free_gb * 10**9)
    if args.scope not in ("bounded", "full"):
        raise ValueError("Invalid E005 scope")

    config, transform = load_configuration(args.probe)
    config["loki_root"] = str(args.loki_root or config["loki_root"])
    if not args.utonia_code or not args.tiny_checkpoint:
        raise ValueError("Pinned Utonia code and Tiny checkpoint paths are required")
    if checksum(args.tiny_checkpoint) != TINY_SHA256:
        raise ValueError("Tiny-Utonia checkpoint SHA-256 mismatch")
    if args.scope == "full":
        if args.estimate is None or not args.estimate.is_file():
            raise ValueError("Full E005 cache requires a completed bounded-cache estimate")
        estimate_record = json.loads(args.estimate.read_text())
        projected = estimate_record.get("projection", {}).get("projected_total_bytes")
        if estimate_record.get("status") != "bounded-native-check" or type(projected) is not int:
            raise ValueError("Invalid bounded-cache sizing evidence")
        free = shutil.disk_usage(args.outputs_root).free
        if free < projected + floor:
            raise OSError(f"Full E005 cache needs {projected} estimated bytes plus {floor} free; {free} available")
    else:
        estimate_record, projected = None, None

    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    progress = {"format": FORMAT, "status": "incomplete", "scope": args.scope,
        "started_utc": datetime.now(timezone.utc).isoformat(), "command": sys.orig_argv,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"])).hexdigest(), "host": platform.node(),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "completed_scenes": 0, "failures": []}
    atomic_json(output / "cache.json", progress)
    catalog = None
    encoders = {}
    protected = {}
    writer = None
    try:
        catalog = FeatureCatalog(args.outputs_root, "loki", config, transform)
        all_groups = sorted({t["group"] for t in catalog.tracks.values()})
        if args.scope == "full":
            groups = all_groups
        elif args.groups:
            requested = json.loads(args.groups.read_text())
            groups = sorted(set(requested))
            if not groups or not set(groups).issubset(all_groups):
                raise ValueError("Bounded E005 groups must be nonempty frozen train/validation LOKI scenarios")
        else:
            groups = _representative_groups(catalog)
        tracks, rgb_targets, point_key_set, sample_population = _population(catalog, set(groups))
        _, _, _, full_population = _population(catalog, set(all_groups))
        if full_population["split_tracks"] != {"training": 8574, "validation": 1861}:
            raise ValueError("Frozen LOKI E005 train/validation population changed")
        scope = "complete" if set(groups) == set(all_groups) and args.scope == "full" else "bounded-native-check"
        protected = dict(catalog.protected)
        protected.update({str(Path(config[k]).resolve()): checksum(config[k]) for k in ("dino_weights",)})
        protected[str(Path(args.tiny_checkpoint).resolve())] = checksum(args.tiny_checkpoint)
        protected[str(Path(args.probe / "probe.json").resolve())] = checksum(args.probe / "probe.json")
        protected[str(Path(transform).resolve())] = checksum(transform)
        from tracklabel.native_source.inspection import native_features
        from tracklabel import encoders as pretrained, features
        implementations = {m.__name__: checksum(m.__file__) for m in (features, native_features, pretrained)}
        if args.scope == "full" and estimate_record.get("population") != catalog.identity:
            raise ValueError("Bounded estimate belongs to a different frozen LOKI population")
        progress.update(dataset="loki", population=catalog.identity, selected_groups=groups,
            expected={"tracks": sample_population["tracks"], "rgb_candidates": sample_population["rgb_candidates"],
                      "point_sweeps": len(point_key_set), "point_targets": sample_population["point_targets"]},
            full_population=full_population,
            provenance={"DINO": {"revision": DINO_REVISION, "checkpoint_sha256": checksum(config["dino_weights"]),
                                  "crop": "3x max box side; centered; bicubic; mean padding; 256 square",
                                  "output": "16x16x768 patch tokens; fp16 stored; batches of 8"},
                "Tiny-Utonia": {"code_revision": UTONIA_REVISION, "checkpoint_revision": TINY_REVISION,
                    "checkpoint_sha256": TINY_SHA256, "scale": .2, "grid_size_scaled": .01,
                    "stages": {"stage3": {"level": 2, "channels": 72}, "stage5": {"level": 4, "channels": 216}},
                    "coordinate_storage": "native physical coordinates, fp32",
                    "selection": "union of target-centered 20 m world-horizontal cylinders; representative centroids"},
                "implementation_sha256": implementations},
            minimum_free_bytes=floor, bounded_estimate=str(args.estimate) if args.estimate else None)
        atomic_json(output / "cache.json", progress)
        if shutil.disk_usage(output).free < floor:
            raise OSError("Insufficient disk space before E005 extraction")
        with isolated_extraction():
            encoders["dino"] = ImageEncoder(config["dino_code"], config["dino_weights"], args.device)
            encoders["tiny"] = TinyUtoniaEncoder(args.utonia_code, args.tiny_checkpoint, args.device)
        writer = E005Writer(output, floor)
        dino_batches = 0
        online_probe = {"rgb": None, "lidar": None}

        for scene_index, group in enumerate(groups, 1):
            catalog.source_snapshots.pop(group, None)
            before = catalog.source_identity(group)
            writer.begin_scene(group)
            scene = catalog.manifest["scenes"][group]
            frame_reader = catalog.native_reader(group)
            by_key = defaultdict(list)
            for (g, key), rows in rgb_targets.items():
                if g == group:
                    by_key[key] = sorted(rows)
            rgb_keys = sorted(by_key, key=int)
            crops, crop_refs = [], []

            def flush_rgb():
                nonlocal dino_batches
                if not crops:
                    return
                with isolated_extraction():
                    _, patches = encoders["dino"].descriptors(torch.stack(crops), patches=True)
                dino_batches += 1
                if online_probe["rgb"] is None:
                    online_probe["rgb"] = [{"group": group, "key": key, "locator": locator}
                                            for key, locator, _ in crop_refs]
                references = defaultdict(list)
                values = patches.reshape(-1, 256, 768)
                for (key, locator, box_crop), patch in zip(crop_refs, values):
                    references[key].append((locator, box_crop, patch))
                for key, records in references.items():
                    writer.add_rgb_batch(key, [(locator, box) for locator, box, _ in records],
                                         np.stack([patch for _, _, patch in records]))
                crops.clear(); crop_refs.clear()

            for key, image, boxes in native_camera(frame_reader, group, rgb_keys,
                    [track["track_id"] for track in tracks if track["group"] == group], scene):
                writer.summaries["rgb_candidates"] += len(by_key[str(key)])
                if image is None:
                    continue
                for locator, _, track_id in by_key[str(key)]:
                    box = boxes.get(track_id)
                    pixels, detail = square_crop(image, box, expansion=3.)
                    if pixels is None:
                        continue
                    crop_box = rgb_crop_box(box, image.size, detail["bounds_pixels"])
                    crops.append(normalized_crop(pixels))
                    crop_refs.append((str(key), locator, crop_box))
                    if len(crops) == DINO_BATCH:
                        flush_rgb()
            flush_rgb()

            point_keys = sorted((key for g, key in catalog.frames if g == group), key=int)
            point_reader, anchors = _native_anchors(catalog, group, point_keys)
            participants = sorted({locator for key in point_keys for locator in catalog.frames[group, key]})
            for frame in native_scene(point_reader, group, point_keys,
                    [catalog.tracks[locator]["track_id"] for locator in participants], scene, include_rgb=False):
                key = str(frame["key"])
                locators = sorted(catalog.frames[group, key])
                if online_probe["lidar"] is None and locators:
                    online_probe["lidar"] = {"group": group, "key": key, "locator": locators[0]}
                boxes = {}
                for locator in locators:
                    box = frame["boxes"].get(catalog.tracks[locator]["track_id"])
                    if box is None:
                        raise ValueError("Frozen usable LOKI observation lost its native cuboid")
                    boxes[locator] = box
                if frame["world_from_native"] is None or not valid_pose(frame["world_from_native"]):
                    raise ValueError("Frozen usable LOKI frame lost its native pose")
                points = frame["points"] if frame["points"] is not None else np.zeros((0, 4), np.float32)
                with isolated_extraction():
                    stage3, stage5 = encoders["tiny"].stages(points)
                masks = {"stage3": [], "stage5": []}
                for locator in locators:
                    for level, values in (("stage3", stage3), ("stage5", stage5)):
                        relative = relative_xyz(values[1], boxes[locator][0], frame["world_from_native"], anchors[locator])
                        masks[level].append(np.linalg.norm(relative[:, :2], axis=1) <= 20.)
                target_data = {locator: {"box": [*boxes[locator][0], *boxes[locator][1], float(boxes[locator][2])],
                    "anchor": anchors[locator]} for locator in locators}
                union_values = {}
                for level, values in (("stage3", stage3), ("stage5", stage5)):
                    union = np.logical_or.reduce(masks[level]) if masks[level] else np.zeros(len(values[0]), bool)
                    rows = np.flatnonzero(union)
                    remap = np.full(len(union), -1, np.int64)
                    remap[rows] = np.arange(len(rows), dtype=np.int64)
                    union_values[level] = (values[0][rows], values[1][rows])
                    for locator, selected in zip(locators, masks[level]):
                        target_data[locator]["indices" + level[-1]] = remap[np.flatnonzero(selected)]
                writer.add_points(key, union_values["stage3"], union_values["stage5"], target_data, frame["world_from_native"])
            catalog.source_snapshots.pop(group, None)
            after = catalog.source_identity(group)
            if before != after:
                raise ValueError("Native LOKI scene changed during E005 preparation")
            scene_record = writer.finish_scene(before)
            progress["completed_scenes"] = scene_index
            progress["last_scene"] = group
            progress["summary"] = dict(writer.summaries)
            progress["elapsed_seconds"] = time.perf_counter() - started
            progress["free_bytes"] = shutil.disk_usage(output).free
            progress["scene_manifest_sha256"] = scene_record["sha256"]
            atomic_json(output / "cache.json", progress)
            if scene_index == 1 or scene_index % 10 == 0 or scene_index == len(groups):
                print(f"LOKI E005: {scene_index}/{len(groups)} scenes, "
                      f"{writer.rows['rgb_features']} valid RGB crops, "
                      f"{writer.rows['stage3_features']} stage3 / {writer.rows['stage5_features']} stage5 tokens, "
                      f"{shutil.disk_usage(output).free/1e9:.1f} GB free", flush=True)

        if any(checksum(path) != digest for path, digest in protected.items()):
            raise ValueError("Protected E005 source or encoder asset changed")
        arrays, payload_bytes = writer.finish()
        tracks_record = {"format": FORMAT, "population": catalog.identity, "tracks": [
            {k: t[k] for k in ("locator", "group", "archive", "split", "slots", "source_keys", "times_us", "sha256")}
            for t in sorted(tracks, key=lambda item: item["locator"])]}
        atomic_json(output / "tracks.json", tracks_record)
        projection = None
        if scope == "bounded-native-check":
            sample_rgb_bytes = arrays["rgb_features"]["bytes"] + arrays["rgb_boxes"]["bytes"]
            sample_lidar_bytes = sum(arrays[name]["bytes"] for name in
                ("stage3_features", "stage3_coords", "stage5_features", "stage5_coords", "stage3_indices", "stage5_indices"))
            full_rgb_candidates, full_point_sweeps = full_population["rgb_candidates"], full_population["point_sweeps"]
            projection_rgb = (sample_rgb_bytes * full_rgb_candidates // max(1, sample_population["rgb_candidates"]))
            projection_lidar = (sample_lidar_bytes * full_point_sweeps // max(1, len(point_key_set)))
            projection = {"sample_groups": groups, "sample_rgb_candidates": sample_population["rgb_candidates"],
                "full_rgb_candidates": full_rgb_candidates, "sample_point_sweeps": len(point_key_set),
                "full_point_sweeps": full_point_sweeps, "sample_rgb_bytes": sample_rgb_bytes,
                "sample_lidar_bytes_including_indices": sample_lidar_bytes,
                "projected_rgb_bytes": projection_rgb, "projected_lidar_bytes_including_indices": projection_lidar,
                "projected_total_bytes": projection_rgb + projection_lidar,
                "current_free_bytes": shutil.disk_usage(output).free,
                "minimum_free_bytes": floor,
                "headroom_after_projected_cache": shutil.disk_usage(output).free - projection_rgb - projection_lidar,
                "qualification": "Linear group-average projection from bounded native encodings; scene variation remains unmeasured."}
        status = "complete" if scope == "complete" else "bounded-native-check"
        manifest = {"format": FORMAT, "status": status, "dataset": "loki", "scope": scope,
            "created_utc": datetime.now(timezone.utc).isoformat(), "revision": progress["revision"],
            "population": catalog.identity, "selected_groups": groups, "full_population": full_population,
            "tracks_sha256": checksum(output / "tracks.json"), "arrays": arrays, "scenes": writer.scenes,
            "summary": dict(writer.summaries), "payload_bytes": payload_bytes,
            "minimum_free_bytes": floor, "projection": projection,
            "provenance": progress["provenance"], "protected_files": len(protected),
            "online_probe": online_probe,
            "extractors": {"dino": {"calls": dino_batches, "batch_size": DINO_BATCH},
                "tiny": {"calls": encoders["tiny"].calls, "seconds": encoders["tiny"].seconds}},
            "finite_checked_at_write": True
        }
        atomic_json(output / "manifest.json", manifest)
        progress.update(status=status, finished_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.perf_counter() - started, payload_bytes=payload_bytes,
            summary=dict(writer.summaries), projection=projection, manifest_sha256=checksum(output / "manifest.json"))
    except BaseException:
        progress["status"] = "failed"
        progress["failures"].append(traceback.format_exc())
        raise
    finally:
        if writer is not None:
            writer.close()
        for encoder in encoders.values():
            del encoder
        encoders.clear()
        gc.collect()
        if str(args.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        changed = [path for path, digest in protected.items() if not Path(path).is_file() or checksum(path) != digest]
        progress.update(protected_files=len(protected), changed_files=changed,
            finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - started)
        if changed:
            progress["status"] = "failed"
        atomic_json(output / "cache.json", progress)
        if changed:
            raise ValueError("Protected E005 source or encoder asset changed")
    print(f"E005 {progress['status']}: {output}", flush=True)
    return progress
