import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tracklabel.evaluation import save_predictions
from scripts.evaluate import evaluate_archive


class CustomEvaluationTests(unittest.TestCase):
    def test_custom_prediction_archive_uses_fixed_five_fold_protocol(self):
        rows = []
        folds = []
        sequences = [[f"train/{4 * fold + index:04d}" for index in range(4)] for fold in range(5)]
        for fold in range(5):
            folds.append({
                "evaluation_fold": fold,
                "evaluation_groups": [json.dumps([sequence]) for sequence in sequences[fold]],
                "validation_groups": [json.dumps([sequence]) for sequence in sequences[(fold + 1) % 5]],
            })
            for index in range(200):
                sequence = sequences[fold][index // 50]
                target = index % 4
                logits = np.full((1, 4), -2.0)
                logits[0, target] = 1.0 if index == 0 else 8.0
                rows.append({
                    "locator": f"{sequence}/track-{index:03d}",
                    "sequence": sequence,
                    "group": json.dumps([sequence]),
                    "model": "custom-test",
                    "logits": logits,
                    "targets": np.array([target], dtype=np.int64),
                    "gt_valid": np.array([True]),
                })

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "predictions.npz"
            fold_plan = root / "fold-plan.json"
            save_predictions(archive, rows)
            fold_plan.write_text(json.dumps({"folds": folds}))

            report = evaluate_archive(archive, fold_plan, root / "evaluation")

            self.assertEqual(report["tracks"], 1000)
            self.assertEqual(report["metrics"]["four_state"]["pooled_oof"]["macro_f1"], 1.0)
            self.assertEqual(report["metrics"]["binary"]["pooled_oof"]["macro_f1"], 1.0)
            self.assertEqual(report["ltt"]["four_state"]["skipped_track_error"], 0.0)
            self.assertTrue((root / "evaluation" / "metrics.csv").is_file())
            self.assertTrue((root / "evaluation" / "ltt.csv").is_file())
            self.assertTrue((root / "evaluation" / "fold-00" / "assessment-predictions.npz").is_file())


if __name__ == "__main__":
    unittest.main()
