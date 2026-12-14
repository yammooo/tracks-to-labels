import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from tracklabel.head_fit import fit_head


@unittest.skipIf(torch is None, "PyTorch is only needed for adaptation")
class HeadFitTests(unittest.TestCase):
    def test_update_zero_is_kept_on_strict_ce_tie_and_metadata_survives(self):
        rows = []
        for locator, length in (("fit-a", 1), ("fit-b", 3)):
            rows.append({
                "features": np.zeros((length, 128), dtype=np.float32),
                "source_logits": np.zeros((length, 4), dtype=np.float32),
                "targets": np.zeros(length, dtype=np.int64),
                "gt_valid": np.ones(length, dtype=bool),
                "locator": locator,
                "group": "recording",
                "source_rgb_valid": np.ones(length, dtype=bool),
            })
        development = [dict(rows[0], locator="dev-a"), dict(rows[1], locator="dev-b")]
        assessment = [dict(rows[0], locator="test-a")]
        weight = torch.zeros((4, 128), dtype=torch.float32)
        bias = torch.tensor([0., -1000., -1000., -1000.], dtype=torch.float32)

        # One tiny update exercises the optimizer and persistent loader. Both
        # development checks have the same zero CE, so strict selection keeps
        # the initial source-head checkpoint.
        with patch("tracklabel.head_fit.MAX_UPDATES", 1), \
                patch("tracklabel.head_fit.CHECK_UPDATES", (1,)), \
                patch("tracklabel.head_fit.PATIENCE_UPDATES", 1):
            fitted = fit_head(weight, bias, rows, development, assessment)

        self.assertEqual(fitted["selected_update"], 0)
        self.assertEqual(fitted["actual_optimizer_updates"], 1)
        self.assertEqual(fitted["stopping_reason"], "patience")
        self.assertEqual([row["optimizer_step"] for row in fitted["history"]], [0, 1])
        self.assertEqual([row["selected"] for row in fitted["history"]], [True, False])
        torch.testing.assert_close(fitted["state_dict"]["linear.weight"], weight)
        torch.testing.assert_close(fitted["state_dict"]["linear.bias"], bias)
        row = fitted["assessment"][0]
        self.assertEqual(row["locator"], "test-a")
        self.assertEqual(row["group"], "recording")
        np.testing.assert_array_equal(row["targets"], np.zeros(1, dtype=np.int64))
        np.testing.assert_array_equal(row["gt_valid"], np.ones(1, dtype=bool))
        np.testing.assert_array_equal(row["source_rgb_valid"], np.ones(1, dtype=bool))
        self.assertEqual(row["logits"].shape, (1, 4))
        self.assertNotIn("features", row)
        self.assertNotIn("source_logits", row)


if __name__ == "__main__":
    unittest.main()
