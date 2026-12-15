import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tracklabel.datasets.adaptation import _MODELS, _read_archive
from tracklabel.datasets.adaptation_export import save_extraction


class AdaptationExportTests(unittest.TestCase):
    def test_partial_export_loads_the_saved_track_arrays(self):
        row = {
            "locator": "track-1", "group": "group-1", "archive": "sequence-1.json",
            "frame_indices": [0, 2], "targets": np.asarray([0, 3], dtype=np.int64),
            "gt_valid": np.asarray([True, True]),
            "features": np.arange(256, dtype=np.float32).reshape(2, 128),
            "logits": np.arange(8, dtype=np.float32).reshape(2, 4),
            "source_rgb_valid": np.asarray([True, False]),
            "source_lidar_valid": np.asarray([False, True]),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fold_plan = root / "fold-plan.json"
            fold_plan.write_text(json.dumps({"folds": [{"evaluation_fold": 0,
                "fit_groups": ["group-0"], "validation_groups": ["group-1"],
                "evaluation_groups": ["group-2"]}]}))
            models = {key: [row] for key in _MODELS}
            checkpoints = {key: {"path": root / f"{key}.pt", "epoch": spec["epoch"],
                                 "sha256": key, "state_sha256": "state"}
                           for key, spec in _MODELS.items()}
            output = root / "extraction"
            output.mkdir()
            save_extraction(output, models, checkpoints, fold_plan, complete=False)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "partial")
            for key, entry in manifest["models"].items():
                self.assertEqual(list(entry["features"]), ["development"])
                record = entry["features"]["development"]
                restored, = _read_archive(output / record["path"], record, key,
                                          "development", entry, manifest)
                self.assertEqual(restored["locator"], row["locator"])
                np.testing.assert_array_equal(restored["source_logits"], row["logits"])
                for field in ("features", "targets", "gt_valid", "source_rgb_valid", "source_lidar_valid"):
                    np.testing.assert_array_equal(restored[field], row[field])
