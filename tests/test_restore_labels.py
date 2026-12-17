import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "restore-labels.py"
SPEC = importlib.util.spec_from_file_location("restore_labels", SCRIPT)
restore_labels = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(restore_labels)


class RestoreLabelsTests(unittest.TestCase):
    def test_restores_labels_by_hashed_locator_and_track_offsets(self):
        locator_a = '{"scenario":"scenario_a","track_id":"ped_a"}'
        locator_b = '{"scenario":"scenario_b","track_id":"ped_b"}'
        key_a = hashlib.sha256(locator_a.encode("utf-8")).hexdigest()
        key_b = hashlib.sha256(locator_b.encode("utf-8")).hexdigest()
        native_tracks = {
            key_a: {
                "locator": locator_a,
                "group": "scenario_a",
                "targets": np.array([0, 3], dtype=np.int64),
                "gt_valid": np.array([True, True]),
            },
            key_b: {
                "locator": locator_b,
                "group": "scenario_b",
                "targets": np.array([1], dtype=np.int64),
                "gt_valid": np.array([True]),
            },
        }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            public_path = root / "public.npz"
            output_path = root / "restored.npz"
            logits = np.array([[9., 8., 7., 6.], [1., 2., 3., 4.], [5., 6., 7., 8.]], dtype=np.float32)
            np.savez_compressed(
                public_path,
                logits=logits,
                offsets=np.array([0, 1, 3], dtype=np.int64),
                track_keys=np.array([key_b, key_a], dtype="U64"),
            )

            restore_labels._restore_archive(public_path, output_path, native_tracks)
            with np.load(public_path, allow_pickle=False) as public:
                self.assertEqual(set(public.files), {"logits", "offsets", "track_keys"})
            restored = restore_labels.evaluation.load_predictions(output_path)

        self.assertEqual([row["locator"] for row in restored], [locator_b, locator_a])
        self.assertEqual([row["group"] for row in restored], ["scenario_b", "scenario_a"])
        self.assertEqual([row["targets"].tolist() for row in restored], [[1], [0, 3]])
        self.assertEqual([row["gt_valid"].tolist() for row in restored], [[True], [True, True]])
        np.testing.assert_array_equal(restored[0]["logits"], logits[:1])
        np.testing.assert_array_equal(restored[1]["logits"], logits[1:])


if __name__ == "__main__":
    unittest.main()
