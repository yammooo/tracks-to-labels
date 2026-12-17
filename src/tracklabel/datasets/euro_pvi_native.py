"""Read raw Euro-PVI trajectories and resolve protocol frame inputs."""

from __future__ import annotations

import csv
from hashlib import sha256
import json
import math
from pathlib import Path


_PARTITIONS = {"train": ("train", "seq_train"), "valtest": ("valtest", "seq_valtest")}
_FRAME_FIELDS = ("split", "seq", "frame", "sensor_key", "yaw", "rgb_valid", "depth_valid")


def _rounded_vector(value):
    """Match the four-decimal coordinate precision of the supplied preparation."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    try:
        result = [round(float(component), 4) for component in value]
    except (TypeError, ValueError):
        return None
    return result if all(math.isfinite(component) for component in result) else None


def _flag(value, field):
    try:
        flag = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {field} flag in camera-frames.csv: {value!r}") from error
    if flag not in (0, 1):
        raise ValueError(f"Invalid {field} flag in camera-frames.csv: {value!r}")
    return bool(flag)


class NativeEuroPVI:
    """Expose raw trajectory frames and protocol-declared native sensor paths.

    `protocol` may be a path to `camera-frames.csv` or its containing folder.
    The compact CSV stores hashed sensor filename stems, input-validity flags,
    and the project-derived camera yaw needed to reproduce the model inputs.
    Raw positions and camera coordinates always come directly from Euro-PVI.
    """

    def __init__(self, root, protocol):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Euro-PVI raw root does not exist: {self.root}")

        protocol_path = Path(protocol).expanduser().resolve()
        if protocol_path.is_dir():
            protocol_path = protocol_path / "camera-frames.csv"
        if not protocol_path.is_file():
            raise FileNotFoundError(f"Euro-PVI camera frame protocol does not exist: {protocol_path}")
        self._protocol = self._read_protocol(protocol_path)
        self._partitions = {}

    @staticmethod
    def _read_protocol(path):
        by_sequence = {}
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != _FRAME_FIELDS:
                raise ValueError(
                    "camera-frames.csv must have columns " + ",".join(_FRAME_FIELDS)
                )
            for row in reader:
                split = row["split"].strip()
                if split not in _PARTITIONS:
                    raise ValueError(f"Unsupported Euro-PVI split in camera-frames.csv: {split!r}")
                try:
                    sequence, frame = int(row["seq"]), int(row["frame"])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Invalid sequence/frame in camera-frames.csv: {row}") from error
                if sequence < 0 or frame < 0:
                    raise ValueError(f"Negative sequence/frame in camera-frames.csv: {row}")
                key = (split, sequence)
                frames = by_sequence.setdefault(key, {})
                if frame in frames:
                    raise ValueError(f"Duplicate camera protocol frame: {split}/{sequence}/{frame}")
                key = row["sensor_key"].strip()
                if key and (len(key) != 64 or any(c not in "0123456789abcdef" for c in key)):
                    raise ValueError(f"Invalid sensor key in camera-frames.csv: {key!r}")
                yaw_text = row["yaw"].strip()
                try:
                    yaw = float(yaw_text) if yaw_text else None
                except ValueError as error:
                    raise ValueError(f"Invalid camera yaw in camera-frames.csv: {yaw_text!r}") from error
                if yaw is not None and not math.isfinite(yaw):
                    raise ValueError(f"Non-finite camera yaw in camera-frames.csv: {yaw_text!r}")
                rgb_valid = _flag(row["rgb_valid"], "rgb_valid")
                depth_valid = _flag(row["depth_valid"], "depth_valid")
                if (rgb_valid or depth_valid) and not key:
                    raise ValueError(f"Valid sensor input has no sensor key: {row}")
                frames[frame] = {
                    "sensor_key": key,
                    "yaw": yaw,
                    "rgb_valid": rgb_valid,
                    "depth_valid": depth_valid,
                }
        if not by_sequence:
            raise ValueError(f"No frame rows in camera protocol: {path}")
        return by_sequence

    def _partition(self, split):
        if split not in _PARTITIONS:
            raise ValueError(f"Unsupported Euro-PVI split: {split!r}")
        if split not in self._partitions:
            filename, raw_partition = _PARTITIONS[split]
            path = self.root / "traj_data" / f"{filename}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Euro-PVI trajectory JSON is missing: {path}")
            with path.open(encoding="utf-8") as source:
                saved = json.load(source)
            if not isinstance(saved, dict) or not isinstance(saved.get("ts_anno_dict"), dict) or not isinstance(saved.get("seq_ts_dict"), dict):
                raise ValueError(f"Unexpected Euro-PVI trajectory schema: {path}")
            self._partitions[split] = (path, raw_partition, saved)
        return self._partitions[split]

    def load_raw_frames(self, sequence_id):
        """Return `(traj_json_path, frames_by_index)` for one labeled sequence.

        Frames are limited to the union of timesteps represented by the supplied
        benchmark labels. `rgb` points to the original `.webp`; `lidar` points to
        its original depth `.exr` and is decoded by the extraction adapter.
        """
        try:
            split, sequence_text = str(sequence_id).split("/", 1)
            sequence = int(sequence_text)
        except (ValueError, TypeError) as error:
            raise ValueError(f"Expected Euro-PVI sequence ID '<split>/<seq>': {sequence_id!r}") from error
        protocol = self._protocol.get((split, sequence))
        if not protocol:
            raise KeyError(f"No camera protocol rows for {split}/{sequence:04d}")

        annotation_path, raw_partition, saved = self._partition(split)
        sequence_key = str(sequence)
        frame_keys = saved["seq_ts_dict"].get(sequence_key)
        if not isinstance(frame_keys, list):
            raise KeyError(f"No raw trajectory frames for {split}/{sequence:04d} in {annotation_path}")

        raw_directory = self.root / "raw_data" / raw_partition / f"{sequence:04d}"
        if not raw_directory.is_dir():
            raise FileNotFoundError(f"Euro-PVI raw sequence is missing: {raw_directory}")
        timestamps = {
            sha256(path.stem.encode()).hexdigest(): path.stem
            for pattern in ("images/*.webp", "depth/*.exr")
            for path in raw_directory.glob(pattern) if path.stem.isdecimal()
        }
        frames = {}
        timestamp_annotations = saved["ts_anno_dict"]
        for frame_index, inputs in sorted(protocol.items()):
            if frame_index >= len(frame_keys):
                raise ValueError(
                    f"Protocol frame {frame_index} is outside {split}/{sequence:04d} "
                    f"trajectory length {len(frame_keys)}"
                )
            frame_key = frame_keys[frame_index]
            expected_key = f"{sequence}_{frame_index}"
            if frame_key != expected_key:
                raise ValueError(
                    f"Unexpected trajectory key at {split}/{sequence:04d}/{frame_index}: "
                    f"{frame_key!r} (expected {expected_key!r})"
                )
            timestamp_record = timestamp_annotations.get(frame_key)
            if not isinstance(timestamp_record, dict):
                raise KeyError(f"Missing raw Euro-PVI frame annotation: {frame_key}")
            records = timestamp_record.get("annotations", [])
            ego_record = next((agent for agent in records if agent.get("class") == "ego"), None)
            ego_pos = _rounded_vector(ego_record.get("pos")) if ego_record else None

            agents_by_id = {}
            for record in records:
                if record.get("class") == "ego":
                    continue
                try:
                    instance_id = int(record["inst_id"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"Invalid agent identity in Euro-PVI frame {frame_key}") from error
                agent = {
                    "pos": _rounded_vector(record.get("pos")),
                    "cam_pos": _rounded_vector(record.get("org_pos")),
                }
                if str(instance_id) in agents_by_id:
                    raise ValueError(f"Duplicate agent {instance_id} in Euro-PVI frame {frame_key}")
                agents_by_id[str(instance_id)] = agent

            timestamp = timestamps.get(inputs["sensor_key"])
            if timestamp is None and (inputs["rgb_valid"] or inputs["depth_valid"]):
                raise FileNotFoundError(f"No matching sensor file for {sequence_id} frame {frame_index}")
            rgb_path = None
            lidar_path = None
            if inputs["rgb_valid"]:
                candidate = raw_directory / "images" / f"{timestamp}.webp"
                if not candidate.is_file():
                    raise FileNotFoundError(
                        f"camera-frames.csv declares RGB present, but native image is missing: {candidate}"
                    )
                rgb_path = candidate.relative_to(self.root).as_posix()
            if inputs["depth_valid"]:
                candidate = raw_directory / "depth" / f"{timestamp}.exr"
                if not candidate.is_file():
                    raise FileNotFoundError(
                        f"camera-frames.csv declares depth present, but native EXR is missing: {candidate}"
                    )
                lidar_path = candidate.relative_to(self.root).as_posix()

            frames[frame_index] = {
                "frame": frame_index,
                "image_ts": timestamp,
                "rgb": rgb_path,
                "lidar": lidar_path,
                "ego_pos": ego_pos,
                "camera_pose_est": {"yaw": inputs["yaw"]},
                "agents_by_id": agents_by_id,
            }
        return annotation_path, frames
