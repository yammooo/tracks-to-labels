"""Extract ROAD's frozen spatial features from native Waymo components."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from ..datasets.source import _SpatialCache
from ..encoders import DINO_PTH_SHA256, TINY_SHA256, ImageEncoder, TinyUtoniaEncoder
from ..features import DINO_BATCH, normalized_crop, relative_xyz, rgb_crop_box, square_crop
from .catalog import FeatureCatalog
from .data.extraction import isolated_extraction
from .data.preparation import checksum, valid_pose
from .inspection.native_features import native_camera, native_scene


def bounded_road_groups(clips):
    """Cover both splits and include the largest and most populous training clips."""
    def by_slots(split):
        return sorted((group for group, rows in clips.items() if rows[0]["split"] == split),
                      key=lambda group: (sum(row["slots"] for row in clips[group]), group))

    training = by_slots("training")
    validation = by_slots("validation")
    largest = training[-1]
    populous = max((group for group in training if group != largest),
                   key=lambda group: (len(clips[group]), group), default=largest)
    quartiles = {training[len(training) * q // 4] for q in (1, 2, 3)}
    return sorted(quartiles | {largest, populous, validation[len(validation) // 2]})


def _one_ahead(frames):
    """Decode one sweep on CPU while the current sweep is encoded on the GPU."""
    with closing(frames), ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(next, frames, None)
        try:
            while (frame := pending.result()) is not None:
                pending = pool.submit(next, frames, None)
                yield frame
        finally:
            pending.cancel()


def append_sweep(writer, key, stages, targets, world):
    """Write the union of the targets' 20 m cylinders once per encoder stage."""
    united = []
    for level, (features, coords) in zip((3, 5), stages, strict=True):
        masks = {locator: np.linalg.norm(relative_xyz(
            coords, np.asarray(target["box"][:3]), world, target["anchor"])[:, :2], axis=1) <= 20.
            for locator, target in targets.items()}
        union = np.flatnonzero(np.logical_or.reduce(list(masks.values())))
        united.append((features[union], coords[union]))
        row_map = np.empty(len(coords), dtype=np.int64)
        row_map[union] = np.arange(len(union))
        for locator, mask in masks.items():
            targets[locator][f"indices{level}"] = row_map[mask]
    writer.add_points(key, *united, targets, world)


def _write_lidar(writer, reader, group, targets, tracks, scene, tiny):
    if not targets:
        return
    first_keys = {tracks[locator]["source_keys"][0] for locators in targets.values() for locator in locators}
    anchors = {key: row["ego_pose"] for key, row in reader.read_frames(group, first_keys).items()}
    if anchors.keys() != first_keys or not all(map(valid_pose, anchors.values())):
        raise ValueError(f"Missing or invalid ROAD anchor pose for {group}")
    track_ids = [row["track_id"] for row in tracks.values()]
    frames = native_scene(reader, group, targets, track_ids, scene, include_rgb=False)
    with closing(_one_ahead(frames)) as pending:
        for frame in pending:
            key, world = frame["key"], frame["world_from_native"]
            if not valid_pose(world):
                raise ValueError(f"Invalid ROAD sweep pose for {group}/{key}")
            cuboids = {}
            for locator in targets[key]:
                track = tracks[locator]
                center, size, yaw = frame["boxes"][track["track_id"]]
                cuboids[locator] = {"box": [*center, *size, float(yaw)],
                                    "anchor": anchors[track["source_keys"][0]]}
            points = frame["points"]
            with isolated_extraction():
                stages = tiny.stages(points if points is not None else np.empty((0, 4), np.float32))
            append_sweep(writer, key, stages, cuboids, world)


def _write_rgb(writer, reader, group, targets, tracks, scene, dino):
    track_ids = [row["track_id"] for row in tracks.values()]
    crops, refs = [], []

    def flush():
        if not crops:
            return
        with isolated_extraction():
            _, patches = dino.descriptors(torch.stack(crops), patches=True)
        by_frame = defaultdict(list)
        for (key, locator, box), feature in zip(refs, patches.reshape(-1, 256, 768), strict=True):
            by_frame[key].append((locator, box, feature))
        for key, rows in by_frame.items():
            writer.add_rgb_batch(key, [(locator, box) for locator, box, _ in rows],
                                 np.stack([feature for _, _, feature in rows]))
        crops.clear()
        refs.clear()

    for key, image, boxes in native_camera(reader, group, targets, track_ids, scene):
        for locator in targets[key]:
            box = boxes.get(tracks[locator]["track_id"])
            pixels, detail = square_crop(image, box, expansion=3.)
            if pixels is not None:
                crops.append(normalized_crop(pixels))
                refs.append((key, locator, rgb_crop_box(box, image.size, detail["bounds_pixels"])))
                if len(crops) == DINO_BATCH:
                    flush()
    flush()


def build_road_cache(catalog, writer, groups, dino, tiny):
    clips = defaultdict(dict)
    for locator, track in catalog.tracks.items():
        clips[track["group"]][locator] = track
    for index, group in enumerate(groups, 1):
        tracks = clips[group]
        scene = catalog.manifest["scenes"][group]
        source_identity = catalog.source_identity(group)
        reader = catalog.native_reader(group)
        rgb, lidar = defaultdict(list), defaultdict(list)
        writer.begin_scene(group)
        for locator, track in tracks.items():
            keys = track["source_keys"]
            writer.summaries["rgb_candidates"] += sum(key is not None for key in keys)
            for key in set(keys) - {None}:
                rgb[key].append(locator)
            for key, usable in zip(keys, track["point_usable"], strict=True):
                if usable:
                    lidar[key].append(locator)
        _write_lidar(writer, reader, group, lidar, tracks, scene, tiny)
        _write_rgb(writer, reader, group, rgb, tracks, scene, dino)
        catalog.source_snapshots.pop(group)
        if catalog.source_identity(group) != source_identity:
            raise ValueError(f"Native ROAD inputs changed while reading {group}")
        writer.finish_scene(source_identity)
        print(f"ROAD clips {index}/{len(groups)} · {group}", flush=True)


def _projection(catalog, arrays, sampled):
    sizes = {"rgb_candidates": sum(key is not None
                                  for row in catalog.tracks.values() for key in row["source_keys"]),
             "point_sweeps": len(catalog.frames), "point_targets": sum(map(len, catalog.frames.values()))}
    projected = {}
    for name, spec in arrays.items():
        unit = ("rgb_candidates" if name.startswith("rgb") else
                "point_targets" if name.endswith("_indices") else "point_sweeps")
        projected[name] = round(spec["bytes"] * sizes[unit] / sampled[unit])
    return {"projected_arrays_bytes": projected, "projected_total_bytes": sum(projected.values())}


def _check_readback(path, catalog, tracks, setup):
    sensors = set()
    with closing(_SpatialCache(path, "road-waymo", setup, catalog.identity["manifest_sha256"],
                            allow_bounded=True)) as cache:
        for row in tracks:
            for slot in range(row["slots"]):
                if "rgb" not in sensors and len(cache.rgb_frame(row["locator"], slot)):
                    sensors.add("rgb")
                if "lidar" not in sensors and any(map(len, cache.lidar_frame(row["locator"], slot))):
                    sensors.add("lidar")
                if len(sensors) == 2:
                    return
    raise ValueError("Cache readback requires at least one valid RGB and LiDAR slot")


def run_road_cache(args, config, probe):
    from .spatial_cache import SpatialCacheWriter, FORMAT, atomic_json

    workspace = Path(args["workspace"])
    output = Path(args["output"])
    native_root = Path(config["waymo_root"])
    if output.is_relative_to(native_root) or output.parent != workspace / "features":
        raise ValueError("Choose a workspace outside the Waymo data")
    catalog = FeatureCatalog(workspace, "road-waymo", config, probe / "loki-transform.json")
    clips = defaultdict(list)
    for row in catalog.tracks.values():
        clips[row["group"]].append(row)
    if sum(row["split"] == "training" for row in catalog.tracks.values()) != 4380 or len(catalog.tracks) != 5490:
        raise ValueError("Expected 4,380 training and 1,110 validation tracks")

    bounded = args["scope"] == "bounded"
    groups = bounded_road_groups(clips) if bounded else sorted(clips)
    min_free = 20_000_000_000
    required = min_free
    encoders = {"dino_sha256": DINO_PTH_SHA256, "tiny_utonia_sha256": TINY_SHA256}
    if not bounded:
        estimate = json.loads(Path(args["estimate"]).read_text())
        if (estimate.get("population") != catalog.identity or estimate.get("encoders") != encoders
                or not estimate.get("verified")):
            raise ValueError("Build a matching bounded ROAD cache before the full cache")
        required += estimate["projection"]["projected_total_bytes"]
    if shutil.disk_usage(output.parent).free < required:
        raise OSError(f"ROAD cache requires {required / 1e9:.1f} GB free")

    torch.set_num_threads(2)
    with isolated_extraction():
        dino = ImageEncoder(config["dino_code"], config["dino_weights"], args["device"])
        tiny = TinyUtoniaEncoder(args["utonia_code"], args["tiny_weights"], args["device"])
    output.mkdir()
    with closing(SpatialCacheWriter(output, min_free)) as writer:
        build_road_cache(catalog, writer, groups, dino, tiny)
        arrays, payload_bytes = writer.finish()
        scenes = writer.scenes
        projection = _projection(catalog, arrays, writer.summaries)
    fields = ("locator", "group", "archive", "split", "slots", "source_keys", "times_us", "sha256")
    tracks = [{field: row[field] for field in fields} for group in groups for row in clips[group]]
    tracks.sort(key=lambda row: row["locator"])
    tracks_path = output / "tracks.json"
    atomic_json(tracks_path, {"format": FORMAT, "population": catalog.identity, "tracks": tracks})
    manifest_path = output / "manifest.json"
    manifest = {"format": FORMAT, "dataset": "road-waymo",
                "status": "bounded-native-check" if bounded else "complete",
                "population": catalog.identity, "selected_groups": groups,
                "tracks_sha256": checksum(tracks_path), "payload_bytes": payload_bytes,
                "arrays": arrays, "scenes": scenes, "projection": projection, "encoders": encoders}
    atomic_json(manifest_path, manifest)
    try:
        _check_readback(output, catalog, tracks, workspace / "splits/road-waymo/setup.json")
    except Exception:
        manifest_path.unlink()
        raise
    manifest["verified"] = True
    atomic_json(manifest_path, manifest)
    return manifest
