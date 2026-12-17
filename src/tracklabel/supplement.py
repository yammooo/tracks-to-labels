"""CPU replay of the source-transfer and per-class supplement tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import budgets, evaluation
from .timing import write_rows


SOURCE_TRACKS = {"road-waymo": 1110, "loki": 1861}
SOURCE_NAMES = {"road-waymo": "road-waymo", "loki": "loki", "joint": "joint"}
FOLDS = 5
EURO_TRACKS = 1000
CLASS_MODEL = "road-full-e11-budget-100"
SOURCE_MODELS = {
    "road-full-e11": "road-waymo",
    "loki-full-e8": "loki",
    "joint-plain-e6": "joint",
}


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return evaluation.load_predictions(path)


def _source_transfer_rows(inputs: Path) -> list[dict]:
    rows = []
    for validation_source in ("road-waymo", "loki"):
        reference = _read(inputs / "source" / "modalities" / validation_source / "full.npz")
        expected = SOURCE_TRACKS[validation_source]
        if len(reference) != expected:
            raise ValueError(
                f"Expected {expected} {validation_source} validation tracks; found {len(reference)}"
            )

        for model_source in ("road-waymo", "loki", "joint"):
            if model_source == validation_source:
                tracks = reference
            else:
                tracks = _read(
                    inputs / "source" / "transfer" / model_source / f"{validation_source}.npz"
                )
                if len(tracks) != expected:
                    raise ValueError(
                        f"Expected {expected} {validation_source} validation tracks for "
                        f"{model_source}; found {len(tracks)}"
                    )
            evaluation.verify_population(
                reference, tracks, f"{model_source} on {validation_source} validation"
            )
            four_state = evaluation.classification_metrics(
                evaluation._task_population(tracks)
            )["macro_f1"]
            binary = evaluation.classification_metrics(
                evaluation._task_population(tracks, binary=True)
            )["macro_f1"]
            rows.append({
                "source": SOURCE_NAMES[model_source],
                "validation_source": SOURCE_NAMES[validation_source],
                "four_state_macro_f1": four_state,
                "binary_macro_f1": binary,
            })
    return rows


def _class_coverage_rows(inputs: Path) -> list[dict]:
    fold_pairs = {}
    for fold in range(FOLDS):
        development = _read(
            budgets._archive_path(inputs, "road-full-e11", fold, 100, "development")
        )
        assessment = _read(
            budgets._archive_path(inputs, "road-full-e11", fold, 100, "assessment")
        )
        if len(development) != 200 or len(assessment) != 200:
            raise ValueError(
                f"Expected 200 development and assessment tracks in fold {fold} at budget 100"
            )
        if {row["group"] for row in development} & {row["group"] for row in assessment}:
            raise ValueError(f"Development and assessment groups overlap in fold {fold}")
        fold_pairs[fold] = (development, assessment)

    for fold in range(FOLDS):
        evaluation.verify_population(
            fold_pairs[fold][0], fold_pairs[(fold + 1) % FOLDS][1],
            f"ROAD budget 100 fold {fold} development/next assessment",
        )

    assessments = [row for fold in range(FOLDS) for row in fold_pairs[fold][1]]
    if len(assessments) != EURO_TRACKS or len({row["locator"] for row in assessments}) != EURO_TRACKS:
        raise ValueError("ROAD budget 100 assessment archives must cover 1,000 unique tracks")

    summaries = []
    for label_set, binary in (("four_state", False), ("binary", True)):
        class_names = (
            ("not_crossing", "crossing") if binary
            else ("moving", "stopped", "waiting_to_cross", "crossing")
        )
        total_confusion = np.zeros((len(class_names), len(class_names)), dtype=np.float64)
        accepted_confusion = np.zeros_like(total_confusion)

        for development_tracks, assessment_tracks in fold_pairs.values():
            development = evaluation._task_population(development_tracks, binary=binary)
            assessment = evaluation._task_population(assessment_tracks, binary=binary)
            threshold, reject_all, _ = evaluation.calibrated_cutoff(development)
            accepted = (
                np.zeros(len(assessment["scores"]), dtype=bool)
                if reject_all else assessment["scores"] >= threshold
            )
            total_confusion += evaluation._confusion(assessment)
            accepted_confusion += evaluation._confusion(assessment, accepted)

        for class_index, name in enumerate(class_names):
            true_weight = float(total_confusion[class_index, :].sum())
            accepted_true_weight = float(accepted_confusion[class_index, :].sum())
            predicted_weight = float(accepted_confusion[:, class_index].sum())
            correctly_accepted_weight = float(accepted_confusion[class_index, class_index])
            summaries.append({
                "model": CLASS_MODEL,
                "label_set": label_set,
                "class": name,
                "coverage": accepted_true_weight / true_weight if true_weight else None,
                "precision": (
                    correctly_accepted_weight / predicted_weight if predicted_weight else None
                ),
                "correctly_accepted": (
                    correctly_accepted_weight / true_weight if true_weight else None
                ),
            })
    return summaries


def replay_source_transfer(inputs: Path, output: Path) -> list[dict]:
    """Replay source-to-source validation macro-F1 from saved predictions."""
    inputs, output = Path(inputs), Path(output)
    rows = _source_transfer_rows(inputs)
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "source-transfer.csv", rows)
    return rows


def replay_direct_transfer(inputs: Path, output: Path, *, euro_only=False) -> list[dict]:
    """Replay the main-paper source and Euro-PVI transfer table."""
    inputs, output = Path(inputs), Path(output)
    source_rows = [] if euro_only else _source_transfer_rows(inputs)
    loaded = budgets._load_all(inputs, (0,))
    rows = []
    for model, name, *_ in budgets.MODELS[:3]:
        row = {"trained_on": name}
        for validation_source in ("road-waymo", "loki"):
            if euro_only:
                row[f"{validation_source}_four_state_f1"] = None
                row[f"{validation_source}_binary_f1"] = None
                continue
            result = next(
                item for item in source_rows
                if item["source"] == SOURCE_MODELS[model]
                and item["validation_source"] == validation_source
            )
            row[f"{validation_source}_four_state_f1"] = result["four_state_macro_f1"]
            row[f"{validation_source}_binary_f1"] = result["binary_macro_f1"]
        row["euro_pvi_four_state_f1"] = budgets.evaluate_model_budget(
            loaded, model, 0, binary=False
        )["pooled_oof"]["macro_f1"]
        row["euro_pvi_binary_f1"] = budgets.evaluate_model_budget(
            loaded, model, 0, binary=True
        )["pooled_oof"]["macro_f1"]
        rows.append(row)

    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "table-1-direct-transfer.csv", rows)
    return rows


def replay_class_coverage(inputs: Path, output: Path) -> list[dict]:
    """Replay calibrated ROAD per-class coverage and precision at budget 100."""
    inputs, output = Path(inputs), Path(output)
    rows = _class_coverage_rows(inputs)
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "road-e11-100-per-class.csv", rows)
    return rows
