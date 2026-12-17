import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tracklabel.datasets.euro_pvi_native import NativeEuroPVI
from tracklabel.native_source.population import observation_key


class ReleaseInputsTest(unittest.TestCase):
    def test_sensor_key_resolves_local_filenames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "traj_data").mkdir()
            (root / "traj_data/train.json").write_text(json.dumps({
                "seq_ts_dict": {"3": ["3_0"]}, "ts_anno_dict": {"3_0": {"annotations": []}}
            }))
            key = hashlib.sha256(b"12345").hexdigest()
            (root / "camera-frames.csv").write_text(
                "split,seq,frame,sensor_key,yaw,rgb_valid,depth_valid\n"
                f"train,3,0,{key},0.1,1,1\n")
            folder = root / "raw_data/seq_train/0003"
            for filename in ("images/12345.webp", "depth/12345.exr", "images/12346.webp"):
                (folder / filename).parent.mkdir(exist_ok=True, parents=True)
                (folder / filename).touch()
            reader = NativeEuroPVI(root, root)
            _, frames = reader.load_raw_frames("train/0003")
            self.assertEqual(frames[0]["image_ts"], "12345")
            self.assertTrue(frames[0]["lidar"].endswith("12345.exr"))
            (folder / "depth/12345.exr").unlink()
            with self.assertRaises(FileNotFoundError):
                reader.load_raw_frames("train/0003")

    def test_reviewed_action_binding(self):
        row = dict(clip="a", tube_uid="t", frame=1, timestamp=20, actions=["Mov", "Stop"])
        key = observation_key(row)
        self.assertEqual(key, observation_key(row | {"actions": ["Stop", "Mov"]}))
        for field in ("clip", "tube_uid", "timestamp", "frame", "actions"):
            self.assertNotEqual(key, observation_key(row | {field: "different"}))
