import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

from tracklabel.datasets.source import SourceTracks


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_track(path, locator, group, label):
    metadata = {
        "track_locator": locator,
        "source_frames": [1_000_000, 1_200_000],
        "source_time_us": [1_000_000, 1_200_000],
        "native_extent_us": [1_000_000, 1_200_000],
        "native_annotations": [{"label3d": {"intended_actions": label}} for _ in range(2)],
        "availability": [{"loki_2d": True} for _ in range(2)],
    }
    arrays = {
        "ped_position": np.array([[0., 0.], [1., 0.]], dtype=np.float64),
        "ped_velocity": np.array([[1., 0.], [1., 0.]], dtype=np.float64),
        "ego_position": np.zeros((2, 2), dtype=np.float64),
        "ego_velocity": np.zeros((2, 2), dtype=np.float64),
        "ego_yaw": np.zeros(2, dtype=np.float64),
        "ped_position_valid": np.ones(2, dtype=bool),
        "ped_velocity_valid": np.ones(2, dtype=bool),
        "ego_pose_valid": np.ones(2, dtype=bool),
        "ego_velocity_valid": np.ones(2, dtype=bool),
    }
    np.savez_compressed(path, metadata=np.array(json.dumps(metadata)), **arrays)
    return metadata


@unittest.skipIf(torch is None, "PyTorch is an optional GPU-training dependency")
class SourceDataTests(unittest.TestCase):
    def test_reads_frozen_track_geometry_modalities_and_cuboid_flag(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection, bbox, cache = root / "collection", root / "bbox", root / "cache"
            for path in (collection / "tracks", bbox / "tracks", cache / "arrays", cache / "scenes" / "scenario-0"):
                path.mkdir(parents=True, exist_ok=True)
            (collection / "manifest.json").write_text(json.dumps({"status": "complete"}))
            collection_sha = _digest(collection / "manifest.json")
            stats8 = {"mean": [0.] * 8, "scale": [1.] * 8}
            stats6 = {"mean": [0.] * 6, "scale": [1.] * 6}
            identity = np.eye(4).tolist()
            rows, bbox_rows, cache_rows, scene_frames = [], [], [], {}
            raw_arrays = {name: [] for name in (
                "rgb_features", "rgb_boxes", "stage3_features", "stage3_coords",
                "stage5_features", "stage5_coords", "stage3_indices", "stage5_indices")}
            i3 = i5 = p3 = p5 = 0
            for split in ("training", "validation"):
                group = f"scenario-{split}"
                locator = json.dumps({"scenario": group, "track_id": split}, separators=(",", ":"), sort_keys=True)
                archive_name = f"{split}.npz"
                metadata = _save_track(collection / "tracks" / archive_name, locator, "scenario-0", "Moving")
                track_sha = _digest(collection / "tracks" / archive_name)
                rows.append({"archive": archive_name, "locator": locator, "group": group,
                             "exclusions": [], "slots": 2, "split": split})
                corners = np.array([[.4, .4, .6, .9], [.41, .4, .61, .9]], dtype=np.float64)
                bbox_values = np.array([[.5, .9, .2, .5, .05, 0.], [.51, .9, .2, .5, .05, 0.]], dtype=np.float64)
                bbox_arrays = {
                    "bbox_features": bbox_values,
                    "bbox_valid": np.ones(2, dtype=bool),
                    "bbox_velocity_valid": np.ones(2, dtype=bool),
                    "bbox_source": np.ones(2, dtype=np.uint8),
                    "loki_2d": np.ones(2, dtype=bool),
                    "road_2d": np.zeros(2, dtype=bool),
                    "waymo_2d": np.zeros(2, dtype=bool),
                    "image_size": np.full((2, 2), 100, dtype=np.int64),
                }
                bbox_ref = {"track_locator": locator, "source_frames": metadata["source_frames"],
                            "source_time_us": metadata["source_time_us"], "track_sha256": track_sha}
                bbox_path = bbox / "tracks" / archive_name
                np.savez_compressed(bbox_path, metadata=np.array(json.dumps(bbox_ref)), **bbox_arrays)
                bbox_rows.append({"archive": archive_name, "locator": locator, "split": split,
                                  "source_track_sha256": track_sha, "bbox_sha256": _digest(bbox_path)})

                for slot, time_us in enumerate(metadata["source_frames"]):
                    raw_arrays["rgb_features"].append(np.full((256, 768), slot + 1, dtype="<f2"))
                    raw_arrays["rgb_boxes"].append(np.array([.25, .25, .75, .75], dtype="<f4"))
                    coords3 = np.array([[0., 0., 0.], [2., 0., 0.]], dtype="<f4")
                    raw_arrays["stage3_features"].append(np.full((2, 72), slot + 1, dtype="<f2"))
                    raw_arrays["stage3_coords"].append(coords3)
                    raw_arrays["stage5_features"].append(np.full((2, 216), slot + 1, dtype="<f2"))
                    raw_arrays["stage5_coords"].append(coords3)
                    raw_arrays["stage3_indices"].append(np.array([0, 1], dtype="<u4"))
                    raw_arrays["stage5_indices"].append(np.array([0, 1], dtype="<u4"))
                    scene_frames.setdefault(group, {})[str(time_us)] = {
                        "rgb": {locator: len(raw_arrays["rgb_features"]) - 1},
                        "targets": {locator: {"box": [0., 0., 0., 2., 2., 2., 0.], "anchor": identity,
                                               "stage3_indices": [i3, 2], "stage5_indices": [i5, 2]}},
                        "lidar": {"world_from_native": identity, "stage3_start": p3, "stage3_count": 2,
                                  "stage5_start": p5, "stage5_count": 2},
                    }
                    i3 += 2
                    i5 += 2
                    p3 += 2
                    p5 += 2
                cache_rows.append({"locator": locator, "group": group, "archive": archive_name,
                                   "split": split, "slots": 2, "source_keys": [str(x) for x in metadata["source_frames"]],
                                   "times_us": metadata["source_time_us"], "sha256": track_sha})

            setup = {
                "schema_version": 1, "stage": "native-tracks-v1", "status": "complete", "dataset": "loki",
                "collection": {"manifest_sha256": collection_sha},
                "tracks": rows, "groups": {f"scenario-{split}": split for split in ("training", "validation")},
                "normalization": {"K+T+R": stats8},
                "native_audit": {"verified_overrides": []},
            }
            setup_path = root / "setup.json"
            setup_path.write_text(json.dumps(setup))
            setup_sha = _digest(setup_path)
            bbox_record = {
                "schema_version": 1, "stage": "native-boxes-v1", "status": "complete", "dataset": "loki",
                "collection": {"manifest_sha256": collection_sha}, "setup": {"sha256": setup_sha},
                "baseline_normalization": stats8, "normalization": stats6,
                "policy": {"baseline": "K+T+R"}, "tracks": bbox_rows,
            }
            (bbox / "manifest.json").write_text(json.dumps(bbox_record))

            arrays_record = {}
            for name, pieces in raw_arrays.items():
                dtype, tail = {
                    "rgb_features": ("<f2", (256, 768)), "rgb_boxes": ("<f4", (4,)),
                    "stage3_features": ("<f2", (72,)), "stage3_coords": ("<f4", (3,)),
                    "stage5_features": ("<f2", (216,)), "stage5_coords": ("<f4", (3,)),
                    "stage3_indices": ("<u4", ()), "stage5_indices": ("<u4", ()),
                }[name]
                value = (np.stack(pieces, axis=0) if name in ("rgb_features", "rgb_boxes")
                         else np.concatenate(pieces, axis=0)).astype(dtype)
                target = cache / "arrays" / f"{name}.bin"
                value.tofile(target)
                arrays_record[name] = {"dtype": dtype, "shape": list(value.shape),
                                       "bytes": target.stat().st_size,
                                       "sha256": _digest(target)}

            scene_specs = {}
            for group, frames in scene_frames.items():
                scene_path = cache / "scenes" / group / "manifest.json"
                scene_path.parent.mkdir(parents=True, exist_ok=True)
                scene_path.write_text(json.dumps({"format": "spatial-features-v1", "group": group,
                                                  "frames": frames}))
                scene_specs[group] = {"path": f"scenes/{group}/manifest.json", "sha256": _digest(scene_path)}
            population = {"dataset": "loki", "manifest_sha256": collection_sha,
                          "setup_sha256": setup_sha, "tracks_sha256": "fixture-population"}
            tracks_path = cache / "tracks.json"
            tracks_path.write_text(json.dumps({"format": "spatial-features-v1",
                                               "population": population, "tracks": cache_rows}))
            cache_manifest = {
                "format": "spatial-features-v1", "status": "complete", "population": population,
                "tracks_sha256": _digest(tracks_path), "arrays": arrays_record,
                "scenes": scene_specs,
                "payload_bytes": sum(row["bytes"] for row in arrays_record.values()),
            }
            (cache / "manifest.json").write_text(json.dumps(cache_manifest))

            data = SourceTracks(cache, collection, setup_path, bbox, "training")
            try:
                self.assertEqual(data.dataset, "loki")
                self.assertEqual(len(data), 1)
                self.assertEqual(data.entries[0], rows[0])
                sample = data[0]
                self.assertEqual(tuple(sample["geometry"].shape), (2, 20))
                self.assertEqual(tuple(sample["flags"].shape), (2, 3))
                self.assertEqual(sample["targets"].tolist(), [0, 0])
                self.assertEqual(sample["gt_valid"].tolist(), [True, True])
                self.assertEqual(tuple(sample["rgb_frames"][0].shape), (256, 772))
                stage3, stage5 = sample["lidar_levels"]
                self.assertEqual(tuple(stage3[0].shape), (2, 77))
                self.assertEqual(tuple(stage5[0].shape), (2, 221))
                self.assertEqual(stage3[0][:, -1].tolist(), [1., 0.])
                self.assertEqual(sample["prediction_metadata"]["group"], "scenario-training")
                replacement = {"baseline": {"mean": [1.] * 8, "scale": [1.] * 8}, "bbox": stats6}
                data.normalization = replacement
                changed = data[0]["geometry"]
                self.assertFalse(torch.equal(sample["geometry"], changed))
            finally:
                data.close()

            tracks_path.write_text(json.dumps({"format": "spatial-features-v1",
                                               "population": population, "tracks": cache_rows[:1]}))
            cache_manifest.update(status="bounded-native-check", tracks_sha256=_digest(tracks_path),
                                  scenes={"scenario-training": scene_specs["scenario-training"]})
            (cache / "manifest.json").write_text(json.dumps(cache_manifest))
            with self.assertRaisesRegex(ValueError, "complete spatial feature cache"):
                SourceTracks(cache, collection, setup_path, bbox, "training")
            bounded = SourceTracks(cache, collection, setup_path, bbox, "training", allow_bounded=True)
            try:
                self.assertEqual(len(bounded), 1)
                self.assertTrue(torch.equal(bounded[0]["targets"], sample["targets"]))
            finally:
                bounded.close()


if __name__ == "__main__":
    unittest.main()
