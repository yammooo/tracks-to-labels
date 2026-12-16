"""Build the ROAD pedestrian index from native ROAD and Waymo v2 files.

ROAD-to-Waymo frame correspondence is an explicit, previously verified input.
This module does not search for clips, infer matches, or use a spatial cache.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import time


_FIELDS = (
    "road_clip_id", "road_frame_1based", "road_annotation_id", "road_split",
    "waymo_split", "segment_context_name", "frame_timestamp_micros", "camera_name",
    "timestamp_basis", "road_tube_uid", "merged_agent_label", "road_box_normalized_json",
    "road_annotation_json", "agent_labels_json", "action_labels_json", "loc_labels_json",
    "has_3d_box", "association_status", "official_laser_object_id", "waymo_3d_type",
    "waymo_3d_label", "semantic_disagreement", "waymo_box3d_center_size_heading_json",
    "waymo_3d_attributes_json",
)
_K = "key."
_LIDAR = "[LiDARBoxComponent]."
_BOX = "[LiDARBoxComponent].box."
_CAMERA_TYPE = "[CameraBoxComponent].type"
_LIDAR_TYPE = "[LiDARBoxComponent].type"
_TYPE_NAMES = {0: "Unknown", 1: "Vehicle", 2: "Pedestrian", 3: "Sign", 4: "Cyclist"}
_POLICY = (
    "ROAD Ped labels are authoritative. Keep officially associated existing 3D boxes "
    "regardless of original Waymo type; preserve original geometry/type and flag semantic "
    "disagreement. No inferred identities or interpolated boxes."
)


def _compact(value) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError(
            "ROAD index building requires PyArrow; install the `road-index` extra."
        ) from error
    return pa, pc, pq


def _component(root: Path, split: str, component: str, scene: str) -> Path:
    path = root / split / component / f"{scene}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing native Waymo component: {path}")
    return path


def _scene_rows(path: Path, columns: list[str], pc, pq, *, camera_front=False):
    table = pq.read_table(path, columns=columns, use_threads=False)
    if camera_front:
        table = table.filter(pc.equal(table[_K + "camera_name"], 1))
    return table.to_pylist()


def _verified_frames(clip: str, entry: dict, mapping: dict, image_rows: list[dict], raw: dict):
    scene = mapping.get("segment_context_name")
    split = mapping.get("waymo_split")
    annotation_splits = [value for value in entry.get("split_ids", []) if value != "all"]
    if mapping.get("road_split") not in annotation_splits:
        raise ValueError(f"{clip}: ROAD split differs from the native annotation")
    if mapping.get("camera_name") != 1:
        raise ValueError(f"{clip}: correspondence is not FRONT camera 1")
    if mapping.get("segment_context_name") != scene or mapping.get("waymo_split") != split:
        raise ValueError(f"{clip}: mapping does not match the annotation entry")
    timestamps = sorted(row[_K + "frame_timestamp_micros"] for row in image_rows)
    if len(timestamps) != len(set(timestamps)):
        raise ValueError(f"{clip}: duplicate FRONT image timestamp")
    contexts = {row[_K + "segment_context_name"] for row in image_rows}
    if contexts != {scene}:
        raise ValueError(f"{clip}: FRONT image keys contain an unexpected scene")
    frame_times = mapping.get("frame_timestamps_micros")
    statuses = mapping.get("frame_statuses")
    if not isinstance(frame_times, dict) or not isinstance(statuses, dict):
        raise ValueError(f"{clip}: mapping lacks frame timestamps/statuses")
    verified = {}
    for frame, frame_entry in entry["frames"].items():
        annotations = frame_entry.get("annos", {}).values()
        if not any("Ped" in _labels(raw, "agent", annotation) for annotation in annotations):
            continue
        status = statuses.get(str(frame), "")
        timestamp = frame_times.get(str(frame))
        index = int(frame) - 1
        if not status.startswith("verified_") or not isinstance(timestamp, int):
            raise ValueError(f"{clip} frame {frame}: pedestrian row lacks verified timestamp")
        if index < 0 or index >= len(timestamps) or timestamps[index] != timestamp:
            raise ValueError(f"{clip} frame {frame}: verified timestamp/order mismatch")
        verified[str(frame)] = timestamp
    return verified, len(timestamps)


def _labels(raw: dict, kind: str, annotation: dict | None = None):
    if annotation is None:
        annotation = raw
    vocabularies = raw["_label_vocabularies"]
    ids = annotation.get(kind + "_ids", [])
    labels = vocabularies[kind]
    if any(not isinstance(index, int) or index < 0 or index >= len(labels) for index in ids):
        raise ValueError(f"Invalid ROAD {kind} label ID")
    return [labels[index] for index in ids]


def _attributes(box: dict) -> dict:
    result = {}
    for key, value in box.items():
        if not key.startswith(_LIDAR):
            continue
        name = key[len(_LIDAR):]
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        result[name] = value
    return result


def _association(identity_status: str, timestamp: int, camera_id, associations, lidar):
    if identity_status != "matched_object_id":
        return "missing_camera_identity", None, []
    ids = associations.get((timestamp, camera_id), set())
    if not ids:
        return "no_official_association", None, []
    if len(ids) != 1:
        return "ambiguous_official_association", None, []
    laser_id = next(iter(ids))
    boxes = lidar.get((timestamp, laser_id), [])
    if not boxes:
        return "associated_3d_box_missing", laser_id, []
    if len(boxes) != 1:
        return "duplicate_3d_key", laser_id, boxes
    kind = boxes[0][_LIDAR_TYPE]
    status = "direct_verified_pedestrian_3d" if kind == 2 else "associated_3d_type_not_pedestrian"
    return status, laser_id, boxes


def _row(clip, frame, aid, annotation, road_split, waymo_split, scene, timestamp,
         camera_id, camera_boxes, associations, lidar, raw):
    camera_id = annotation.get("tube_uid")
    candidates = camera_boxes.get((timestamp, camera_id), []) if camera_id else []
    identity = ("missing_road_object_id" if not camera_id else
                "missing_waymo_object" if not candidates else
                "duplicate_waymo_key" if len(candidates) != 1 else "matched_object_id")
    direct_status, laser_id, boxes = _association(identity, timestamp, camera_id, associations, lidar)
    if boxes:
        if direct_status not in ("direct_verified_pedestrian_3d", "associated_3d_type_not_pedestrian") or identity != "matched_object_id":
            raise ValueError(f"{clip} frame {frame} annotation {aid}: unverified identity reached 3D box")
        if len(boxes) != 1:
            raise ValueError(f"{clip} frame {frame} annotation {aid}: duplicate same-frame LiDAR key")
        box = boxes[0]
        values = [box[_BOX + key] for key in (
            "center.x", "center.y", "center.z", "size.x", "size.y", "size.z", "heading")]
        if (not all(value is not None and math.isfinite(value) for value in values)
                or any(value <= 0 for value in values[3:6])):
            raise ValueError(f"{clip} frame {frame} annotation {aid}: invalid LiDAR geometry")
        kind = box[_LIDAR_TYPE]
        status = "official_id_with_3d_box"
        semantic_disagreement = kind != 2
        geometry = _compact(values)
        attributes = _compact(_attributes(box))
        label = _TYPE_NAMES.get(kind, "Unknown")
    else:
        if direct_status in ("direct_verified_pedestrian_3d", "associated_3d_type_not_pedestrian"):
            raise ValueError(f"{clip} frame {frame} annotation {aid}: verified LiDAR box disappeared")
        status = direct_status
        kind = None
        label = None
        semantic_disagreement = False
        geometry = ""
        attributes = ""

    return {
        "road_clip_id": clip,
        "road_frame_1based": int(frame),
        "road_annotation_id": aid,
        "road_split": road_split,
        "waymo_split": waymo_split,
        "segment_context_name": scene,
        "frame_timestamp_micros": timestamp,
        "camera_name": 1,
        "timestamp_basis": "automatic_verified",
        "road_tube_uid": camera_id,
        "merged_agent_label": "Ped",
        "road_box_normalized_json": _compact(annotation["box"]),
        "road_annotation_json": _compact(annotation),
        "agent_labels_json": _compact(_labels(raw, "agent", annotation)),
        "action_labels_json": _compact(_labels(raw, "action", annotation)),
        "loc_labels_json": _compact(_labels(raw, "loc", annotation)),
        "has_3d_box": bool(boxes),
        "association_status": status,
        "official_laser_object_id": laser_id,
        "waymo_3d_type": kind,
        "waymo_3d_label": label,
        "semantic_disagreement": semantic_disagreement,
        "waymo_box3d_center_size_heading_json": geometry,
        "waymo_3d_attributes_json": attributes,
    }


def _build_clip(clip, entry, mapping, raw, waymo_root: Path, output: Path, pa, pc, pq):
    scene = mapping["segment_context_name"]
    split = mapping["waymo_split"]
    root = waymo_root / split
    image_path = _component(waymo_root, split, "camera_image", scene)
    image_rows = _scene_rows(
        image_path,
        [_K + "segment_context_name", _K + "frame_timestamp_micros", _K + "camera_name"],
        pc, pq, camera_front=True,
    )
    verified_frames, source_frame_count = _verified_frames(clip, entry, mapping, image_rows, raw)

    # Read only native keys needed for the exact official ROAD identity chain.
    box_path = _component(waymo_root, split, "camera_box", scene)
    camera_columns = [
        _K + "segment_context_name", _K + "frame_timestamp_micros",
        _K + "camera_name", _K + "camera_object_id", _CAMERA_TYPE,
    ]
    camera_rows = _scene_rows(box_path, camera_columns, pc, pq, camera_front=True)
    camera_boxes = defaultdict(list)
    for row in camera_rows:
        if row[_K + "segment_context_name"] != scene:
            raise ValueError(f"{clip}: native camera boxes contain an unexpected scene")
        camera_boxes[(row[_K + "frame_timestamp_micros"], row[_K + "camera_object_id"])].append(row)

    association_path = _component(waymo_root, split, "camera_to_lidar_box_association", scene)
    association_columns = [
        _K + "segment_context_name", _K + "frame_timestamp_micros", _K + "camera_name",
        _K + "camera_object_id", _K + "laser_object_id",
    ]
    association_rows = _scene_rows(association_path, association_columns, pc, pq, camera_front=True)
    associations = defaultdict(set)
    for row in association_rows:
        if row[_K + "segment_context_name"] != scene:
            raise ValueError(f"{clip}: native associations contain an unexpected scene")
        laser_id = row[_K + "laser_object_id"]
        if not laser_id:
            raise ValueError(f"{clip}: native camera-to-LiDAR association has an empty LiDAR ID")
        associations[(row[_K + "frame_timestamp_micros"], row[_K + "camera_object_id"])].add(laser_id)

    lidar_path = _component(waymo_root, split, "lidar_box", scene)
    lidar_columns = [
        _K + "segment_context_name", _K + "frame_timestamp_micros", _K + "laser_object_id",
        _LIDAR_TYPE,
    ] + [_BOX + "box." + key for key in (
        "center.x", "center.y", "center.z", "size.x", "size.y", "size.z", "heading")]
    # Keep optional attributes too; these are preserved in the archived index.
    table = pq.read_table(lidar_path, use_threads=False)
    lidar_rows = table.to_pylist()
    lidar = defaultdict(list)
    for row in lidar_rows:
        if row[_K + "segment_context_name"] != scene:
            raise ValueError(f"{clip}: native LiDAR rows contain an unexpected scene")
        lidar[(row[_K + "frame_timestamp_micros"], row[_K + "laser_object_id"])].append(row)

    counts = Counter()
    track_frames = {}
    part_path = output / "parts" / f"{clip}.csv.gz"
    with gzip.open(part_path, "wt", newline="", compresslevel=3, encoding="utf-8") as stream:
        import csv
        writer = csv.DictWriter(stream, fieldnames=_FIELDS)
        for frame, frame_entry in sorted(entry["frames"].items(), key=lambda item: int(item[0])):
            timestamp = verified_frames.get(str(frame))
            if timestamp is None:
                continue
            for aid, annotation in frame_entry.get("annos", {}).items():
                if "Ped" not in _labels(raw, "agent", annotation):
                    continue
                row = _row(
                    clip, frame, aid, annotation, mapping["road_split"], split, scene,
                    timestamp, 1, camera_boxes, associations, lidar, raw,
                )
                writer.writerow(row)
                counts["pedestrian_rows"] += 1
                counts["rows_with_3d_box"] += row["has_3d_box"]
                counts["semantic_disagreements_retained"] += row["semantic_disagreement"]
                counts[row["association_status"]] += 1
                track = track_frames.setdefault(row["road_tube_uid"], [set(), set()])
                track[0].add(str(frame))
                if row["has_3d_box"]:
                    track[1].add(str(frame))

    result = {
        "road_clip_id": clip,
        "counts": dict(counts),
        "tracks": len(track_frames),
        "tracks_with_any_3d": sum(bool(values[1]) for values in track_frames.values()),
        "tracks_with_all_3d": sum(values[0] == values[1] for values in track_frames.values()),
    }
    return result, source_frame_count


def _write_index(road_root: Path, waymo_root: Path, mapping_path: Path, output: Path,
                 clip: str | None):
    pa, pc, pq = _pyarrow()
    if output.exists():
        raise FileExistsError(f"Output must be a fresh directory: {output}")
    input_roots = (road_root.resolve(), waymo_root.resolve(), mapping_path.parent.resolve())
    resolved_output = output.resolve()
    if any(resolved_output.is_relative_to(root) for root in input_roots):
        raise ValueError("Output must be outside the ROAD, Waymo, and mapping input roots")
    started = time.monotonic()
    output.mkdir(parents=True)
    (output / "parts").mkdir()

    road_path = road_root / "road_waymo_trainval_v1.0.json"
    raw = _read_json(road_path)
    raw["_label_vocabularies"] = {
        kind: raw["all_" + kind + "_labels"] if "all_" + kind + "_labels" in raw
        else raw[kind + "_labels"]
        for kind in ("agent", "action", "loc")
    }
    label_vocabularies = raw.pop("_label_vocabularies")
    db = raw.pop("db")
    raw["_label_vocabularies"] = label_vocabularies
    definitions = dict(raw)
    definitions.pop("_label_vocabularies")
    (output / "road_label_definitions.json").write_text(json.dumps(definitions, indent=2), encoding="utf-8")

    mappings = _read_json(mapping_path)
    if not isinstance(mappings, dict):
        raise ValueError("Mapping input must be a JSON object keyed by ROAD clip ID")
    clips = [clip] if clip else sorted(db)
    missing = [key for key in clips if key not in db or key not in mappings]
    if missing:
        raise ValueError(f"ROAD annotation/mapping entries missing: {missing[:5]}")
    summaries = []
    manifests = []
    for key in clips:
        entry = db[key]
        mapping = mappings[key]
        summary, _ = _build_clip(key, entry, mapping, raw, waymo_root, output, pa, pc, pq)
        summaries.append(summary)
        split = mapping["waymo_split"]
        scene = mapping["segment_context_name"]
        component_paths = {
            path.name: str(path / f"{scene}.parquet")
            for path in sorted((waymo_root / split).iterdir())
            if path.is_dir() and (path / f"{scene}.parquet").is_file()
        }
        manifests.append({
            "road_clip_id": key,
            "waymo_split": split,
            "segment_context_name": scene,
            "camera_name": 1,
            "component_paths": component_paths,
        })

    import csv
    with gzip.open(output / "pedestrians.csv.gz", "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=_FIELDS)
        writer.writeheader()
    with (output / "pedestrians.csv.gz").open("ab") as target:
        for key in clips:
            with (output / "parts" / f"{key}.csv.gz").open("rb") as source:
                shutil.copyfileobj(source, target)

    (output / "scene_manifest.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")
    (output / "clip_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    counts = Counter()
    for summary in summaries:
        counts.update(summary["counts"])
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "policy": _POLICY,
        "road_annotation": {
            "path": str(road_path),
            "bytes": road_path.stat().st_size,
        },
        "mapping": {
            "path": str(mapping_path),
            "sha256": _sha256(mapping_path),
            "clip_count": len(mappings),
            "frame_mapping": "verified timestamps only; no inferred or interpolated timestamps",
        },
        "waymo_root": str(waymo_root),
        "clips": len(clips),
        "counts": dict(counts),
        "tracks": sum(row["tracks"] for row in summaries),
        "tracks_with_any_3d": sum(row["tracks_with_any_3d"] for row in summaries),
        "tracks_with_all_3d": sum(row["tracks_with_all_3d"] for row in summaries),
        "seconds": time.monotonic() - started,
        "components_read": [
            "camera_image", "camera_box", "camera_to_lidar_box_association", "lidar_box",
        ],
        "outputs_sha256": {
            name: _sha256(output / name)
            for name in ("pedestrians.csv.gz", "scene_manifest.json", "clip_summary.json",
                         "road_label_definitions.json")
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--road-root", type=Path, required=True)
    parser.add_argument("--waymo-root", type=Path, required=True)
    parser.add_argument("--mapping-json", type=Path, required=True,
                        help="ROAD clip and frame mapping JSON from the paper artifacts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip", help="Build one ROAD clip for a bounded parity check")
    args = parser.parse_args(argv)
    report = _write_index(
        args.road_root.resolve(), args.waymo_root.resolve(), args.mapping_json.resolve(),
        args.output.resolve(), args.clip,
    )
    print(json.dumps({key: report[key] for key in ("clips", "counts", "tracks", "seconds")}, indent=2))


if __name__ == "__main__":
    main()
