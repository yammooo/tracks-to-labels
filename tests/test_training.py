import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from tracklabel.training import equal_track_ce, logical_batches, merged_statistics


@unittest.skipIf(torch is None, "PyTorch is only needed for training and model inference")
class TrainingTests(unittest.TestCase):
    def test_loss_counts_each_track_once(self):
        logits = torch.tensor([[[3., 0.], [10., 0.], [0., 10.]],
                               [[0., 2.], [0., 2.], [0., 2.]]])
        labels = torch.tensor([[0, -100, -100], [0, 0, 0]])
        valid = torch.tensor([[True, False, False], [True, True, True]])
        losses = equal_track_ce(logits, labels, valid, torch.zeros_like(valid))
        expected = -logits.log_softmax(-1)[[0, 1], 0, 0]
        torch.testing.assert_close(losses, expected)

    def test_joint_updates_balance_sources_including_the_tail(self):
        schedule = logical_batches([49, 91], 64, 0)
        first = list(next(schedule))
        self.assertEqual([len(update) for update in first], [64, 64, 12])
        self.assertEqual([sum(index < 49 for index in update) for update in first], [32, 32, 6])
        self.assertEqual(first, list(next(logical_batches([49, 91], 64, 0))))

    def test_joint_normalization_pools_valid_training_moments(self):
        merged = merged_statistics([
            {"count": [1], "mean": [1.], "std": [0.], "threshold": 1e-6},
            {"count": [3], "mean": [3.], "std": [0.], "threshold": 1e-6},
        ])
        self.assertEqual(merged["count"], [4])
        self.assertEqual(merged["mean"], [2.5])
        self.assertAlmostEqual(merged["std"][0], 0.75 ** .5)
