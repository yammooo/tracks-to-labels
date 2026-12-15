"""Read the frozen Euro-PVI embeddings and saved E006c fitting folds."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


_MODELS = {
    "road-full-e11": {"source": "road-waymo", "epoch": 11},
    "loki-full-e8": {"source": "loki", "epoch": 8},
    "joint-plain-e6": {"source": "joint", "epoch": 6},
}
_SPLITS = ("training", "development", "assessment")
_BUDGETS = (25, 50, 100, 250)


def _checksum(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _feature_identity(model_key, split, entry, manifest):
    return {
        "experiment": "E006c-paper-min-ce",
        "checkpoint": model_key,
        "split": split,
        "checkpoint_sha256": entry["checkpoint_sha256"],
        "audit_sha256": manifest["audit_sha256"],
        "subset_plan_sha256": manifest["subset_plan_sha256"],
        "representation": "post-temporal-final-layernorm-128d",
        "normalization": "checkpoint source statistics",
        "dtype": "float32",
    }


def _read_archive(path: Path, record: dict, model_key: str, split: str,
                  entry: dict, manifest: dict) -> list[dict]:
    expected_hash = record.get("sha256")
    if not expected_hash or _checksum(path) != expected_hash:
        raise ValueError(f"Feature archive SHA256 mismatch: {path}")
    with np.load(path, allow_pickle=False) as saved:
        if "metadata" not in saved.files:
            raise ValueError(f"Feature archive has no lineage metadata: {path}")
        identity = json.loads(str(saved["metadata"]))
        arrays = {name: saved[name] for name in saved.files if name != "metadata"}
    if identity != _feature_identity(model_key, split, entry, manifest) or record.get("identity") != identity:
        raise ValueError(f"Feature archive lineage differs from its manifest record: {path}")

    required = {"features", "source_logits", "targets", "gt_valid", "offsets", "locators", "groups"}
    if not required <= arrays.keys():
        raise ValueError(f"Feature archive is missing {sorted(required - arrays.keys())}: {path}")
    features, logits = arrays["features"], arrays["source_logits"]
    targets, valid, offsets = arrays["targets"], arrays["gt_valid"], arrays["offsets"]
    locators, groups = arrays["locators"], arrays["groups"]
    count = len(locators)
    if (features.dtype != np.float32 or features.ndim != 2 or features.shape[1] != 128
            or logits.shape != (len(features), 4) or not np.isfinite(features).all()
            or not np.isfinite(logits).all() or targets.shape != (len(features),)
            or valid.shape != (len(features),) or offsets.shape != (count + 1,)
            or groups.shape != (count,) or offsets[0] != 0 or offsets[-1] != len(features)
            or np.any(np.diff(offsets) <= 0)):
        raise ValueError(f"Invalid Euro-PVI feature archive arrays: {path}")

    archives = arrays.get("archives")
    if archives is not None and archives.shape != (count,):
        raise ValueError(f"Invalid track archive references: {path}")
    rgb_valid = arrays.get("flag__rgb_valid")
    lidar_valid = arrays.get("flag__lidar_valid")
    rows = []
    for index, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        start, end = int(start), int(end)
        row_targets = targets[start:end]
        row_valid = valid[start:end].astype(bool, copy=True)
        if (not row_valid.any() or np.any((row_targets[row_valid] < 0) | (row_targets[row_valid] > 3))
                or np.any(row_targets[~row_valid] != -100)):
            raise ValueError(f"Invalid ground-truth values for {locators[index]} in {path}")
        row = {
            "features": features[start:end].copy(),
            "source_logits": logits[start:end].copy(),
            "targets": row_targets.astype(np.int64, copy=True),
            "gt_valid": row_valid,
            "locator": str(locators[index]),
            "group": str(groups[index]),
        }
        if archives is not None:
            row["archive"] = str(archives[index])
        if rgb_valid is not None:
            if rgb_valid.shape != (len(features),):
                raise ValueError(f"Invalid RGB validity flags: {path}")
            row["source_rgb_valid"] = rgb_valid[start:end].astype(bool, copy=True)
        if lidar_valid is not None:
            if lidar_valid.shape != (len(features),):
                raise ValueError(f"Invalid LiDAR validity flags: {path}")
            row["source_lidar_valid"] = lidar_valid[start:end].astype(bool, copy=True)
        rows.append(row)
    return rows


def _state_sha256(state: dict) -> str:
    digest = sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _load_head(base: Path, key: str, entry: dict) -> tuple[object, object]:
    try:
        import torch
    except ImportError as error:  # Keep the CPU replay package Torch-optional.
        raise RuntimeError("Head fitting inputs require the optional CPU PyTorch dependency") from error

    checkpoint_path = _resolve(base, entry.get("checkpoint_path", ""))
    if not entry.get("checkpoint_sha256") or not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing source checkpoint for {key}: {checkpoint_path}")
    if _checksum(checkpoint_path) != entry["checkpoint_sha256"]:
        raise ValueError(f"Source checkpoint SHA256 mismatch: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("epoch") != _MODELS[key]["epoch"] or entry.get("epoch") != _MODELS[key]["epoch"]:
        raise ValueError(f"Unexpected source checkpoint epoch for {key}")
    state = checkpoint.get("model_state")
    if not isinstance(state, dict) or _state_sha256(state) != entry.get("state_sha256"):
        raise ValueError(f"Source checkpoint model-state SHA256 mismatch: {checkpoint_path}")
    if entry.get("head") != {"weight": "model_state.head.weight", "bias": "model_state.head.bias"}:
        raise ValueError(f"Unexpected source head lineage for {key}")
    weight, bias = state.get("head.weight"), state.get("head.bias")
    if (weight is None or bias is None or tuple(weight.shape) != (4, 128)
            or tuple(bias.shape) != (4,)):
        raise ValueError(f"Expected a 128-to-4 source head for {key}")
    return weight.detach().cpu().clone(), bias.detach().cpu().clone()


def _same_population(reference: list[dict], candidate: list[dict], context: str) -> None:
    if [row["locator"] for row in reference] != [row["locator"] for row in candidate]:
        raise ValueError(f"Euro-PVI track population differs: {context}")
    for left, right in zip(reference, candidate, strict=True):
        if (left["group"] != right["group"]
                or ("archive" in left) != ("archive" in right)
                or ("archive" in left and left["archive"] != right["archive"])
                or not np.array_equal(left["targets"], right["targets"])
                or not np.array_equal(left["gt_valid"], right["gt_valid"])
                or left["features"].shape[0] != right["features"].shape[0]):
            raise ValueError(f"Euro-PVI labels, groups, or lengths differ at {left['locator']}: {context}")
        for flag in ("source_rgb_valid", "source_lidar_valid"):
            if (flag in left) != (flag in right):
                raise ValueError(f"Euro-PVI flag schema differs: {context}")
            if flag in left and not np.array_equal(left[flag], right[flag]):
                raise ValueError(f"Euro-PVI source availability differs at {left['locator']}: {context}")


def load_models(manifest_path: str | Path) -> dict:
    """Load the three pinned E006c embeddings and their source linear heads.

    Archive and checkpoint paths may be relative to the manifest or remain the
    original absolute Aalto paths. The returned rows combine the three saved
    feature partitions and are sorted by track locator.
    """
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("status") != "complete"
            or manifest.get("experiment") != "E006c-paper-min-ce"
            or not manifest.get("audit_sha256") or not manifest.get("subset_plan_sha256")):
        raise ValueError(f"Not a complete E006c minimum-CE feature manifest: {manifest_path}")
    entries = manifest.get("models", {})
    loaded = {}
    for key, expected in _MODELS.items():
        entry = entries.get(key)
        if not isinstance(entry, dict):
            raise ValueError(f"Missing required source model {key}")
        if (entry.get("source") != expected["source"] or entry.get("epoch") != expected["epoch"]
                or entry.get("arm") != "g-rgb-utonia"
                or entry.get("checkpoint_sha256") is None):
            raise ValueError(f"Unexpected source checkpoint identity for {key}")
        rows = []
        for split in _SPLITS:
            record = entry.get("features", {}).get(split)
            if not isinstance(record, dict) or not record.get("path"):
                raise ValueError(f"Missing {split} embedding archive for {key}")
            path = _resolve(manifest_path.parent, record["path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            rows.extend(_read_archive(path, record, key, split, entry, manifest))
        rows.sort(key=lambda row: row["locator"])
        locators = [row["locator"] for row in rows]
        if len(rows) != 1000 or len(set(locators)) != 1000:
            raise ValueError(f"Expected 1,000 unique Euro-PVI tracks for {key}, found {len(rows)}")
        weight, bias = _load_head(manifest_path.parent, key, entry)
        loaded[key] = {"rows": rows, "weight": weight, "bias": bias,
                       "checkpoint_sha256": entry["checkpoint_sha256"]}

    reference = loaded["road-full-e11"]["rows"]
    for key in ("loki-full-e8", "joint-plain-e6"):
        _same_population(reference, loaded[key]["rows"], key)
    return loaded


def _selected_locators(records: list[dict], fold: int, budget: int) -> list[str]:
    locators = [record["locator"] for record in records]
    if len(locators) != budget or len(set(locators)) != budget:
        raise ValueError(f"Fold {fold}: saved {budget}-track subset has invalid cardinality")
    return locators


def load_folds(fold_plan: str | Path, budget_reference: str | Path, rows: list[dict]) -> list[dict]:
    """Return exact saved E006c fitting subsets and timestamp-grouped folds."""
    fold_plan = Path(fold_plan)
    budget_reference = Path(budget_reference)
    plan = json.loads(fold_plan.read_text())
    folds = plan.get("folds", [])
    if len(folds) != 5 or [row.get("evaluation_fold") for row in folds] != list(range(5)):
        raise ValueError("Expected the saved E006c five-fold plan in fold order")
    by_locator = {row["locator"]: row for row in rows}
    if len(by_locator) != len(rows):
        raise ValueError("Duplicate Euro-PVI track locator")
    if len(rows) != 1000:
        raise ValueError(f"Expected the full 1,000-track Euro-PVI population, found {len(rows)}")
    prepared = []
    for fold in folds:
        index = fold["evaluation_fold"]
        fit_groups = set(fold.get("fit_groups", []))
        validation_groups = set(fold.get("validation_groups", []))
        evaluation_groups = set(fold.get("evaluation_groups", []))
        if (not fit_groups or not validation_groups or not evaluation_groups
                or fit_groups & validation_groups or fit_groups & evaluation_groups
                or validation_groups & evaluation_groups):
            raise ValueError(f"Fold {index}: timestamp groups overlap or are missing")
        fit_pool = [row for row in rows if row["group"] in fit_groups]
        development = [row for row in rows if row["group"] in validation_groups]
        assessment = [row for row in rows if row["group"] in evaluation_groups]
        if (len(fit_pool), len(development), len(assessment)) != (600, 200, 200):
            raise ValueError(f"Fold {index}: expected 600/200/200 fit/development/assessment tracks")

        selected_by_budget = {
            100: _selected_locators(
                [{"locator": locator} for locator in fold.get("fit_track_locators", [])], index, 100)
        }
        subset_path = budget_reference / f"fold-{index:02d}" / "subset-plans.json"
        saved = json.loads(subset_path.read_text())
        if saved.get("protocol", {}).get("fold") != index:
            raise ValueError(f"Fold {index}: saved subset plan has wrong fold identity")
        saved_budgets = saved.get("fit_budgets", {})
        for budget in (25, 50, 250):
            spec = saved_budgets.get(str(budget))
            if not isinstance(spec, dict) or not isinstance(spec.get("selected_tracks"), list):
                raise ValueError(f"Fold {index}: missing saved {budget}-track subset")
            selected_by_budget[budget] = _selected_locators(spec["selected_tracks"], index, budget)

        fit_locators = {row["locator"] for row in fit_pool}
        for budget in _BUDGETS:
            selected = set(selected_by_budget[budget])
            if not selected <= fit_locators:
                raise ValueError(f"Fold {index}: {budget}-track subset escapes the fitting pool")
        if not (set(selected_by_budget[25]) <= set(selected_by_budget[50])
                <= set(selected_by_budget[100]) <= set(selected_by_budget[250])):
            raise ValueError(f"Fold {index}: saved fitting subsets are not nested")
        prepared.append({
            "fold": index,
            "fitting": {
                budget: sorted(selected_by_budget[budget])
                for budget in _BUDGETS
            },
            "development": sorted(row["locator"] for row in development),
            "assessment": sorted(row["locator"] for row in assessment),
        })
    return prepared
