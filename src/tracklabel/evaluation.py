"""CPU metrics for replaying saved track-level prediction archives."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


FOUR_STATE_NAMES = ("Moving", "Stopped", "Waiting to cross", "Crossing")
BINARY_NAMES = ("Not crossing", "Crossing")
ERROR_TARGET = 0.05
TARGET_COVERAGE = 0.60


def save_predictions(path, tracks):
    """Write complete unpadded prediction timelines to the replay archive format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("logits", "targets", "gt_valid", *(key for key in tracks[0] if key.startswith("source_")))
    arrays = {field: np.concatenate([track[field] for track in tracks]) for field in fields}
    offsets = np.cumsum([0] + [len(track["targets"]) for track in tracks])
    metadata = [{key: value for key, value in track.items() if key not in fields} for track in tracks]
    np.savez_compressed(path, offsets=offsets, metadata=np.array(json.dumps(metadata)), **arrays)


def load_predictions(path: Path) -> list[dict]:
    """Load one pickle-free archive written by the project prediction saver."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {"logits", "targets", "gt_valid", "offsets", "metadata"}
        missing = required.difference(archive.files)
        if "targets" in missing and "track_keys" in archive:
            raise ValueError(
                f"{path} contains predictions only. Run scripts/restore-labels.py first "
                "or use scripts/reproduce.py euro-pvi for the dataset-free replay."
            )
        if missing:
            raise ValueError(f"{path} is missing archive fields {sorted(missing)}")
        logits = archive["logits"]
        targets = archive["targets"]
        valid = archive["gt_valid"]
        offsets = archive["offsets"]
        metadata = json.loads(str(archive["metadata"]))
        source_flags = {key: archive[key] for key in archive.files if key.startswith("source_")}

    if logits.ndim != 2 or logits.shape[1] != 4:
        raise ValueError(f"{path} must contain four-state logits")
    if targets.ndim != 1 or valid.shape != targets.shape or len(logits) != len(targets):
        raise ValueError(f"{path} has inconsistent timeline arrays")
    if any(values.shape != targets.shape for values in source_flags.values()):
        raise ValueError(f"{path} has source flags on a different timeline")
    if offsets.ndim != 1 or len(offsets) != len(metadata) + 1:
        raise ValueError(f"{path} has invalid track offsets")
    if offsets[0] != 0 or offsets[-1] != len(targets) or (np.diff(offsets) < 0).any():
        raise ValueError(f"{path} offsets do not span its timelines")
    if not np.isfinite(logits).all() or targets.dtype.kind not in "iu" or valid.dtype.kind not in "biu":
        raise ValueError(f"{path} contains invalid logits, labels, or validity flags")

    rows = []
    for index, item in enumerate(metadata):
        start, end = offsets[index:index + 2]
        row = dict(item)
        row["logits"] = logits[start:end].astype(np.float64, copy=False)
        row["targets"] = targets[start:end].astype(np.int64, copy=False)
        row["gt_valid"] = valid[start:end].astype(bool, copy=False)
        row.update({key: value[start:end] for key, value in source_flags.items()})
        rows.append(row)
    validate_tracks(rows)
    return rows


def validate_tracks(tracks: list[dict]) -> None:
    if not tracks:
        raise ValueError("Prediction population is empty")
    seen = set()
    for row in tracks:
        locator = row.get("locator")
        if not isinstance(locator, str) or not locator or locator in seen:
            raise ValueError("Every track needs a unique locator")
        seen.add(locator)
        logits = np.asarray(row["logits"], dtype=np.float64)
        targets = np.asarray(row["targets"])
        valid = np.asarray(row["gt_valid"], dtype=bool)
        if logits.shape != (len(targets), 4) or valid.shape != targets.shape:
            raise ValueError(f"Invalid prediction shapes for {locator}")
        if not np.isfinite(logits).all() or targets.dtype.kind not in "iu":
            raise ValueError(f"Invalid prediction values for {locator}")
        if not valid.any():
            raise ValueError(f"Track {locator} has no scored labels")
        labels = targets[valid]
        if ((labels < 0) | (labels >= 4)).any():
            raise ValueError(f"Track {locator} has a target outside the four-state ontology")
        if not isinstance(row.get("group"), str) or not row["group"]:
            raise ValueError(f"Track {locator} has no timestamp-group identity")


def verify_population(reference: list[dict], candidate: list[dict], context: str) -> None:
    """Ensure paired predictions describe exactly the same tracks and labels."""
    left = {row["locator"]: row for row in reference}
    right = {row["locator"]: row for row in candidate}
    if len(left) != len(reference) or left.keys() != right.keys():
        raise ValueError(f"Track population mismatch: {context}")
    for locator, row in left.items():
        other = right[locator]
        if (row["group"] != other["group"]
                or not np.array_equal(row["targets"], other["targets"])
                or not np.array_equal(row["gt_valid"], other["gt_valid"])):
            raise ValueError(f"Labels or timelines differ for {locator}: {context}")


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or not np.isfinite(logits).all():
        raise ValueError("Expected a finite two-dimensional logit array")
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def _task_probabilities(logits: np.ndarray, binary: bool, *, binary_from_logits: bool = False) -> np.ndarray:
    if binary and binary_from_logits:
        # Qwen's archived letter log-probabilities were pooled in log space.
        return softmax(np.column_stack((np.logaddexp.reduce(logits[:, :3], axis=1), logits[:, 3])))
    probabilities = softmax(logits)
    if not binary:
        return probabilities
    pooled = np.column_stack((probabilities[:, :3].sum(axis=1), probabilities[:, 3]))
    binary_logits = np.log(np.maximum(pooled, np.finfo(np.float64).tiny)).astype(np.float32)
    return softmax(binary_logits)


def _task_population(tracks: list[dict], binary: bool = False, *, binary_from_logits: bool = False) -> dict:
    validate_tracks(tracks)
    fields = {key: [] for key in ("scores", "predicted", "targets", "weights", "track")}
    for index, row in enumerate(tracks):
        gt = row["gt_valid"]
        probabilities = _task_probabilities(row["logits"], binary, binary_from_logits=binary_from_logits)[gt]
        labels = row["targets"][gt]
        if binary:
            labels = (labels == 3).astype(np.int64)
        fields["scores"].append(probabilities.max(axis=1))
        fields["predicted"].append(probabilities.argmax(axis=1))
        fields["targets"].append(labels)
        fields["weights"].append(np.full(len(labels), 1.0 / len(labels), dtype=np.float64))
        fields["track"].append(np.full(len(labels), index, dtype=np.int64))
    return {key: np.concatenate(values) for key, values in fields.items()} | {
        "track_count": len(tracks),
        "frame_count": sum(len(values) for values in fields["scores"]),
        "class_count": 2 if binary else 4,
    }


def _confusion(population: dict, accepted: np.ndarray | None = None) -> np.ndarray:
    target = population["targets"]
    prediction = population["predicted"]
    weights = population["weights"]
    if accepted is None:
        accepted = np.ones(len(target), dtype=bool)
    classes = population["class_count"]
    index = target[accepted] * classes + prediction[accepted]
    return np.bincount(index, weights=weights[accepted], minlength=classes * classes).reshape(classes, classes)


def classification_metrics(population: dict) -> dict:
    confusion = _confusion(population)
    true = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    diagonal = np.diag(confusion)
    denominator = true + predicted
    f1 = np.divide(2 * diagonal, denominator, out=np.zeros_like(diagonal), where=denominator > 0)
    names = FOUR_STATE_NAMES if population["class_count"] == 4 else BINARY_NAMES
    return {
        "macro_f1": float(np.mean(f1)),
        "class_f1": {name: float(value) for name, value in zip(names, f1, strict=True)},
        "accuracy": float(diagonal.sum() / confusion.sum()),
        "confusion": confusion.tolist(),
    }


def _risk(population: dict, accepted: np.ndarray) -> dict:
    accepted = np.asarray(accepted, dtype=bool)
    weights = population["weights"]
    wrong = population["predicted"] != population["targets"]
    total_weight = float(weights.sum())
    accepted_weight = float(weights[accepted].sum())
    incorrect_weight = float(weights[accepted & wrong].sum())
    return {
        "total_weight": total_weight,
        "accepted_weight": accepted_weight,
        "incorrect_weight": incorrect_weight,
        "coverage": accepted_weight / total_weight if total_weight else None,
        "error": incorrect_weight / accepted_weight if accepted_weight else None,
        "accepted_frames": int(accepted.sum()),
        "incorrect_frames": int((accepted & wrong).sum()),
    }


def _coverage_curve(population: dict) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and risk at each descending confidence threshold, retaining ties."""
    scores = population["scores"]
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    end = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    weights = population["weights"][order]
    wrong = (population["predicted"] != population["targets"])[order]
    accepted_weight = np.cumsum(weights)[end]
    incorrect_weight = np.cumsum(weights * wrong)[end]
    coverage = accepted_weight / population["track_count"]
    error = np.divide(incorrect_weight, accepted_weight, out=np.full_like(accepted_weight, np.nan),
                      where=accepted_weight > 0)
    return sorted_scores[end], np.column_stack((coverage, error))


def fixed_coverage(population: dict, target: float = TARGET_COVERAGE) -> dict:
    if not 0 < target <= 1:
        raise ValueError("Coverage target must be in (0, 1]")
    thresholds, curve = _coverage_curve(population)
    index = min(int(np.searchsorted(curve[:, 0], target, side="left")), len(thresholds) - 1)
    threshold = float(thresholds[index])
    return _risk(population, population["scores"] >= threshold) | {
        "target_coverage": target,
        "threshold": threshold,
    }


def calibrated_cutoff(development: dict, error_target: float = ERROR_TARGET) -> tuple[float | None, bool, dict]:
    """Choose the highest-coverage development threshold within the error target."""
    if not 0 <= error_target <= 1:
        raise ValueError("Error target must be in [0, 1]")
    thresholds, curve = _coverage_curve(development)
    eligible = np.flatnonzero(curve[:, 1] <= error_target)
    if not len(eligible):
        rejected = np.zeros(len(development["scores"]), dtype=bool)
        return None, True, _risk(development, rejected)
    index = eligible[np.argmax(curve[eligible, 0])]
    threshold = float(thresholds[index])
    accepted = development["scores"] >= threshold
    metrics = _risk(development, accepted)
    if metrics["error"] is None or metrics["error"] > error_target + 1e-12:
        raise AssertionError("Calibration threshold violates its error target")
    return threshold, False, metrics


def apply_cutoff(population: dict, threshold: float | None, reject_all: bool) -> dict:
    accepted = np.zeros(len(population["scores"]), dtype=bool) if reject_all else population["scores"] >= threshold
    return _risk(population, accepted)


def evaluate_fold(development_tracks: list[dict], assessment_tracks: list[dict], *, binary: bool) -> dict:
    development = _task_population(development_tracks, binary)
    assessment = _task_population(assessment_tracks, binary)
    threshold, reject_all, calibration = calibrated_cutoff(development)
    return {
        "threshold": threshold,
        "reject_all": reject_all,
        "development_at_cutoff": calibration,
        "assessment_at_cutoff": apply_cutoff(assessment, threshold, reject_all),
        "assessment_at_60": fixed_coverage(assessment),
        "development_metrics": classification_metrics(development),
        "assessment_metrics": classification_metrics(assessment),
        "assessment_population": assessment,
    }


def pooled_risk(rows: list[dict]) -> dict:
    total = sum(row["total_weight"] for row in rows)
    accepted = sum(row["accepted_weight"] for row in rows)
    incorrect = sum(row["incorrect_weight"] for row in rows)
    return {
        "total_weight": total,
        "accepted_weight": accepted,
        "incorrect_weight": incorrect,
        "coverage": accepted / total if total else None,
        "error": incorrect / accepted if accepted else None,
    }


def mean_sd(values: list[float | None]) -> dict:
    values = np.asarray([value for value in values if value is not None], dtype=np.float64)
    return {
        "mean": float(values.mean()) if len(values) else None,
        "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
        "n": int(len(values)),
    }
