import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tracklabel import evaluation


def track(locator, logits, targets, group=None, valid=None):
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    return {
        "locator": locator,
        "group": group or locator,
        "logits": logits,
        "targets": targets,
        "gt_valid": np.ones(len(targets), dtype=bool) if valid is None else np.asarray(valid, dtype=bool),
    }


class EvaluationTests(unittest.TestCase):
    def test_track_weighting_and_full_four_class_width(self):
        population = evaluation._task_population([
            track("a", [[4, 0, 0, 0], [4, 0, 0, 0]], [0, 0]),
            track("b", [[0, 4, 0, 0]], [1]),
        ])
        self.assertEqual(population["class_count"], 4)
        self.assertAlmostEqual(population["weights"].sum(), 2.)
        metrics = evaluation.classification_metrics(population)
        self.assertAlmostEqual(metrics["macro_f1"], .5)
        self.assertEqual(metrics["class_f1"]["Waiting to cross"], 0.)
        self.assertEqual(metrics["class_f1"]["Crossing"], 0.)

    def test_equal_confidence_predictions_remain_tied(self):
        population = evaluation._task_population([
            track("a", [[2, 0, 0, 0]], [0]),
            track("b", [[2, 0, 0, 0]], [0]),
        ])
        result = evaluation.fixed_coverage(population, .6)
        self.assertEqual(result["accepted_weight"], 2.)
        self.assertEqual(result["coverage"], 1.)

    def test_binary_classification_uses_aggregated_probabilities(self):
        logits = np.log([[.2, .2, .2, .4]])
        population = evaluation._task_population([track("a", logits, [3])], binary=True)
        self.assertEqual(population["class_count"], 2)
        self.assertEqual(population["predicted"].tolist(), [0])
        self.assertAlmostEqual(population["scores"][0], .6, places=6)
        self.assertEqual(population["targets"].tolist(), [1])

    def test_development_cutoff_maximizes_coverage_under_error_target(self):
        development = evaluation._task_population([
            track("a", [[8, 0, 0, 0], [0, 1, 0, 0]], [0, 0]),
            track("b", [[0, 0, 0, 8], [0, 0, 8, 0]], [3, 2]),
        ])
        threshold, reject_all, metrics = evaluation.calibrated_cutoff(development, .0)
        self.assertFalse(reject_all)
        self.assertIsNotNone(threshold)
        self.assertEqual(metrics["error"], 0.)
        self.assertEqual(metrics["coverage"], .75)

    def test_prediction_archive_round_trip(self):
        row = track("a", [[1, 0, 0, 0]], [0])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "predictions.npz"
            np.savez_compressed(path, logits=row["logits"].astype(np.float32),
                targets=row["targets"], gt_valid=row["gt_valid"], offsets=np.asarray([0, 1]),
                metadata=np.asarray(json.dumps([{"locator": "a", "group": "recording"}])))
            loaded = evaluation.load_predictions(path)
        self.assertEqual(loaded[0]["locator"], "a")
        self.assertTrue(np.array_equal(loaded[0]["targets"], row["targets"]))


if __name__ == "__main__":
    unittest.main()
