import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from tracklabel.datasets import adaptation


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@unittest.skipIf(torch is None, "PyTorch is only needed for adaptation")
class AdaptationInputTests(unittest.TestCase):
    def test_load_models_reads_portable_archives_and_checks_shared_population(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / "extraction"
            manifest = {"status": "complete", "experiment": "euro-pvi-embeddings-v1",
                "audit_sha256": "audit", "subset_plan_sha256": "subsets", "models": {}}
            partitions = (("training", 0, 337), ("development", 337, 531),
                          ("assessment", 531, 1000))
            for model_number, (key, spec) in enumerate(adaptation._MODELS.items()):
                state = {"head.weight": torch.full((4, 128), float(model_number)),
                         "head.bias": torch.zeros(4)}
                checkpoint = {"epoch": spec["epoch"], "model_state": state}
                checkpoint_path = base / "checkpoints" / f"{key}.pt"
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(checkpoint, checkpoint_path)
                entry = {"source": spec["source"], "arm": "g-rgb-utonia",
                    "epoch": spec["epoch"], "checkpoint_path": f"checkpoints/{key}.pt",
                    "checkpoint_sha256": adaptation._checksum(checkpoint_path),
                    "state_sha256": adaptation._state_sha256(state),
                    "head": {"weight": "model_state.head.weight", "bias": "model_state.head.bias"},
                    "features": {}}
                for split, start, end in partitions:
                    count = end - start
                    identity = {"experiment": "euro-pvi-embeddings-v1", "checkpoint": key,
                        "split": split, "checkpoint_sha256": entry["checkpoint_sha256"],
                        "audit_sha256": manifest["audit_sha256"],
                        "subset_plan_sha256": manifest["subset_plan_sha256"],
                        "representation": "post-temporal-final-layernorm-128d",
                        "normalization": "checkpoint source statistics", "dtype": "float32"}
                    archive_path = base / "features" / key / f"{split}.npz"
                    archive_path.parent.mkdir(parents=True, exist_ok=True)
                    locators = np.asarray([f"track-{index:04d}" for index in range(start, end)])
                    arrays = {"features": np.full((count, 128), model_number, dtype=np.float32),
                        "source_logits": np.zeros((count, 4), dtype=np.float32),
                        "targets": np.zeros(count, dtype=np.int64),
                        "gt_valid": np.ones(count, dtype=np.bool_),
                        "offsets": np.arange(count + 1, dtype=np.int64),
                        "locators": locators,
                        "groups": np.asarray([f"group-{index // 5:04d}" for index in range(start, end)]),
                        "archives": np.asarray([f"sequence-{index // 5:04d}.json"
                                                 for index in range(start, end)]),
                        "flag__rgb_valid": np.ones(count, dtype=np.bool_),
                        "flag__lidar_valid": np.ones(count, dtype=np.bool_),
                        "metadata": np.asarray(json.dumps(identity, sort_keys=True))}
                    np.savez(archive_path, **arrays)
                    entry["features"][split] = {"path": str(archive_path.relative_to(base)),
                        "sha256": adaptation._checksum(archive_path), "identity": identity}
                manifest["models"][key] = entry
            manifest_path = base / "manifest.json"
            _write_json(manifest_path, manifest)

            models = adaptation.load_models(manifest_path)

        self.assertEqual(list(models), list(adaptation._MODELS))
        rows = models["road-full-e11"]["rows"]
        self.assertEqual(len(rows), 1000)
        self.assertEqual([row["locator"] for row in rows], sorted(row["locator"] for row in rows))
        self.assertEqual(rows[7]["features"].shape, (1, 128))
        self.assertTrue(rows[7]["source_rgb_valid"].all())
        self.assertTrue(rows[7]["source_lidar_valid"].all())
        self.assertEqual(tuple(models["road-full-e11"]["weight"].shape), (4, 128))
        self.assertEqual(tuple(models["road-full-e11"]["bias"].shape), (4,))
        self.assertEqual(len(models["road-full-e11"]["checkpoint_sha256"]), 64)

    def test_load_folds_uses_saved_nested_locators_and_separate_groups(self):
        rows = [{"locator": f"track-{index:04d}", "group": f"group-{index // 5:04d}"}
                for index in range(1000)]
        chunks = [set(f"group-{group:04d}" for group in range(start, start + 40))
                  for start in range(0, 200, 40)]
        folds = []
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            budget_reference = root / "protocol"
            for index in range(5):
                evaluation = chunks[index]
                development = chunks[(index + 1) % 5]
                fitting = set().union(*(chunks[offset] for offset in range(5)
                                         if offset not in (index, (index + 1) % 5)))
                fit_rows = [row for row in rows if row["group"] in fitting]
                fit_rows.sort(key=lambda row: row["locator"])
                saved_budgets = {str(budget): {"selected_tracks": [
                    {"locator": row["locator"]} for row in fit_rows[:budget]]}
                    for budget in (25, 50, 250)}
                _write_json(budget_reference / f"fold-{index:02d}" / "subset-plans.json",
                            {"protocol": {"fold": index}, "fit_budgets": saved_budgets})
                folds.append({"evaluation_fold": index, "fit_groups": sorted(fitting),
                    "validation_groups": sorted(development), "evaluation_groups": sorted(evaluation),
                    "fit_track_locators": [row["locator"] for row in fit_rows[:100]]})
            fold_plan = root / "fold-plan.json"
            _write_json(fold_plan, {"folds": folds})

            prepared = adaptation.load_folds(fold_plan, budget_reference, rows)

        self.assertEqual(len(prepared), 5)
        fold = prepared[0]
        self.assertEqual((len(fold["fitting"][25]), len(fold["fitting"][50]),
                          len(fold["fitting"][100]), len(fold["fitting"][250])), (25, 50, 100, 250))
        self.assertEqual(fold["fitting"][25], sorted(fold["fitting"][25]))
        self.assertEqual(fold["fitting"][25], fold["fitting"][50][:25])
        self.assertEqual(fold["fitting"][50], fold["fitting"][100][:50])
        self.assertEqual(fold["fitting"][100], fold["fitting"][250][:100])
        roles = [{row["group"] for row in rows if row["locator"] in fold[key]}
                 for key in ("development", "assessment")]
        self.assertFalse(roles[0] & roles[1])


if __name__ == "__main__":
    unittest.main()
