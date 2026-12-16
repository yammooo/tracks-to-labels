"""Index prepared source tracks and the native frames used for spatial caches."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json

from .data.preparation import checksum, load_track, source_times, valid_pose
from .datasets import loki, road_waymo


def identity_digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


class FeatureCatalog:
    """Frozen training/validation tracks and their usable native sensor frames."""

    def __init__(self, outputs_root, dataset, config, transform):
        self.dataset, self.config = dataset, config
        root = Path(outputs_root).resolve()
        self.collection = root / "tracks" / dataset
        setup_path = root / "splits" / dataset / "setup.json"
        manifest_path = self.collection / "manifest.json"
        self.setup, self.manifest = (json.loads(path.read_text()) for path in (setup_path, manifest_path))
        if (self.setup["status"] != "complete"
                or checksum(manifest_path) != self.setup["collection"]["manifest_sha256"]):
            raise ValueError("Frozen source setup/collection mismatch")
        self.tracks = {}
        self.frames = defaultdict(list)
        for entry in self.setup["tracks"]:
            if entry["exclusions"] or entry["split"] not in ("training", "validation"):
                continue
            archive = entry["archive"]
            if Path(archive).name != archive or not archive.endswith(".npz"):
                raise ValueError("Unsafe saved-track reference")
            path = self.collection / "tracks" / archive
            metadata, arrays = load_track(path)
            if (metadata["track_locator"] != entry["locator"]
                    or len(metadata["source_frames"]) != entry["slots"]
                    or self.setup["groups"][entry["group"]] != entry["split"]
                    or entry["locator"] in self.tracks):
                raise ValueError("Frozen track identity/split/length mismatch")
            track_id = json.loads(entry["locator"]).get("track_id", json.loads(entry["locator"]).get("tube_uid"))
            keys = metadata["source_frames"]
            usable = [
                key is not None and metadata["anchor_valid"] and arrays["ped_position_valid"][slot]
                and arrays["ego_pose_valid"][slot] and metadata["availability"][slot].get("native_3d", False)
                for slot, key in enumerate(keys)
            ]
            track = {**entry, "track_id": track_id, "source_keys": keys,
                     "times_us": source_times(metadata), "point_usable": usable,
                     "sha256": checksum(path)}
            self.tracks[entry["locator"]] = track
            for slot, usable_slot in enumerate(usable):
                if usable_slot:
                    self.frames[entry["group"], str(keys[slot])].append(entry["locator"])
        manifest_sha = checksum(manifest_path)
        self.identity = {
            "dataset": dataset,
            "manifest_sha256": manifest_sha,
            "setup_sha256": checksum(setup_path),
            "tracks_sha256": identity_digest(sorted((key, track["sha256"])
                                                       for key, track in self.tracks.items())),
        }
        self.protected = {str(manifest_path): manifest_sha, str(setup_path): self.identity["setup_sha256"]}
        self.transform = Path(transform)
        if dataset == "loki" and json.loads(self.transform.read_text()) != self.manifest["sources"]["transform"]:
            raise ValueError("LOKI transform differs from frozen collection")
        self.reader = None
        self.active_group = None
        self.source_snapshots = {}
        self.anchors = {}

    def source_identity(self, group):
        if group not in self.source_snapshots:
            if self.dataset == "loki":
                root = Path(self.config["loki_root"] or self.manifest["sources"]["root"])
                paths = sorted(path for _, fields in loki.frame_files(root / group) for path in fields.values() if path)
            else:
                scene = self.manifest["scenes"][group]
                native_root = Path(self.config["waymo_root"]) if self.config.get("waymo_root") else None
                paths = [road_waymo.component_path(scene, component, native_root) for component in (
                    "camera_image", "camera_box", "camera_calibration", "vehicle_pose", "lidar", "lidar_pose",
                    "lidar_calibration", "lidar_box", "camera_to_lidar_box_association")]
                paths = [path for path in paths if path is not None]
            stamps = []
            for path in paths:
                if not path.is_file():
                    raise ValueError(f"Required native source missing: {path}")
                stat = path.stat()
                stamps.append([str(path.resolve()), stat.st_size, stat.st_mtime_ns])
            self.source_snapshots[group] = identity_digest(stamps)
        return self.source_snapshots[group]

    def native_reader(self, group):
        if self.reader is None:
            if self.dataset == "loki":
                self.reader = loki.TrackReader(self.config["loki_root"] or self.manifest["sources"]["root"],
                                               self.transform)
            else:
                index = self.config["road_index"] or self.manifest["sources"]["index"]
                native_root = Path(self.config["waymo_root"]) if self.config.get("waymo_root") else None
                self.reader = road_waymo.TrackReader(index, native_root)
                if self.reader.sources["sha256"] != self.manifest["sources"]["sha256"]:
                    raise ValueError("Frozen ROAD index mismatch")
        if self.active_group != group:
            actual = self.reader.index_scene(group)["provenance"]
            frozen = self.manifest["scenes"][group]
            fields = (("annotation_odometry_sha256",) if self.dataset == "loki"
                      else ("component_sha256", "association_ids"))
            if any(actual[field] != frozen[field] for field in fields):
                raise ValueError("Native scene changed from frozen collection")
            self.active_group = group
        return self.reader
