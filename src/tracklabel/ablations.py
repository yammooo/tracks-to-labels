"""CPU replay of the paper's temporal and sensor ablations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import budgets, evaluation
from .timing import write_rows


FOLDS = 5
SOURCE_TRACKS = {"road-waymo": 1110, "loki": 1861}
EURO_TRACKS = 1000
EURO_FRAMES = 15606


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return evaluation.load_predictions(path)


def _validate_euro(tracks: list[dict], context: str) -> None:
    frames = sum(int(row["gt_valid"].sum()) for row in tracks)
    if len(tracks) != EURO_TRACKS or frames != EURO_FRAMES:
        raise ValueError(f"Expected 1,000 tracks / 15,606 scored frames for {context}; got {len(tracks)} / {frames}")


def _source_rows(inputs: Path, category: str, models: tuple[str, ...]) -> list[dict]:
    rows = []
    for source in ("road-waymo", "loki"):
        reference = None
        for model in models:
            path = inputs / "source" / category / source / f"{model}.npz"
            if category == "temporal" and model == "bilstm" and not path.is_file():
                path = inputs / "source" / "modalities" / source / "full.npz"
            tracks = _read(path)
            if len(tracks) != SOURCE_TRACKS[source]:
                raise ValueError(f"Expected {SOURCE_TRACKS[source]} {source} validation tracks for {model}")
            if reference is not None:
                evaluation.verify_population(reference, tracks, f"{category} {source} {model}")
            reference = tracks if reference is None else reference
            four = evaluation.classification_metrics(evaluation._task_population(tracks))
            binary = evaluation.classification_metrics(evaluation._task_population(tracks, binary=True))
            rows.append({"source": source, "model": model,
                         "four_state_macro_f1": four["macro_f1"],
                         "binary_macro_f1": binary["macro_f1"], "tracks": len(tracks)})
    return rows


def _load_pairs(inputs: Path, archive_model: str, budget: int) -> dict:
    pairs = {}
    for fold in range(FOLDS):
        development = _read(budgets._archive_path(inputs, archive_model, fold, budget, "development"))
        assessment = _read(budgets._archive_path(inputs, archive_model, fold, budget, "assessment"))
        if len(development) != 200 or len(assessment) != 200:
            raise ValueError(f"Expected 200 development and assessment tracks for {archive_model} fold {fold}")
        if {row["group"] for row in development} & {row["group"] for row in assessment}:
            raise ValueError(f"Development and assessment groups overlap for {archive_model} fold {fold}")
        pairs[fold] = (development, assessment)
    for fold in range(FOLDS):
        evaluation.verify_population(pairs[fold][0], pairs[(fold + 1) % FOLDS][1],
                                     f"{archive_model} fold {fold} development/next assessment")
    assessments = [row for fold in range(FOLDS) for row in pairs[fold][1]]
    if len({row["locator"] for row in assessments}) != EURO_TRACKS:
        raise ValueError(f"Expected 1,000 unique assessment tracks for {archive_model}")
    _validate_euro(assessments, archive_model)
    return pairs


def _track_only_pairs(inputs: Path, reference: dict) -> dict:
    tracks = _read(inputs / "euro-pvi" / "modalities" / "track-only" / "predictions.npz")
    _validate_euro(tracks, "track-only")
    by_locator = {row["locator"]: row for row in tracks}
    pairs = {}
    for fold in range(FOLDS):
        assessment_ref = reference[fold][1]
        development_ref = reference[(fold + 1) % FOLDS][1]
        assessment = [by_locator[row["locator"]] for row in assessment_ref]
        development = [by_locator[row["locator"]] for row in development_ref]
        evaluation.verify_population(assessment_ref, assessment, f"track-only fold {fold} assessment")
        evaluation.verify_population(development_ref, development, f"track-only fold {fold} development")
        pairs[fold] = development, assessment
    return pairs


def _equal_average(rgb: dict, lidar: dict) -> dict:
    pairs = {}
    tiny = np.finfo(np.float64).tiny
    for fold in range(FOLDS):
        averaged = []
        for split in (0, 1):
            left, right = rgb[fold][split], lidar[fold][split]
            evaluation.verify_population(left, right, f"equal-average fold {fold} split {split}")
            by_locator = {row["locator"]: row for row in right}
            mean_rows = []
            for row in left:
                mean = (evaluation.softmax(row["logits"])
                        + evaluation.softmax(by_locator[row["locator"]]["logits"])) / 2
                mean_rows.append(row | {"logits": np.log(np.maximum(mean, tiny)).astype(np.float32)})
            averaged.append(mean_rows)
        pairs[fold] = tuple(averaged)
    return pairs


def _pooled_folds(tracks_by_fold: list[list[dict]], fold_rows: list[dict], binary: bool) -> dict:
    tracks = [row for fold in tracks_by_fold for row in fold]
    macro_f1 = evaluation.classification_metrics(
        evaluation._task_population(tracks, binary=binary))["macro_f1"]
    risk = evaluation.pooled_risk([{
        "total_weight": row["assessment_weight"],
        "accepted_weight": row["accepted_weight_at_60"],
        "incorrect_weight": row["incorrect_weight_at_60"],
    } for row in fold_rows])
    return {"macro_f1": macro_f1, "error_at_60": risk["error"],
            "coverage_at_60": risk["coverage"],
            "fold_error_min": min(row["error_at_60"] for row in fold_rows),
            "fold_error_max": max(row["error_at_60"] for row in fold_rows),
            "tracks": len(tracks)}


def _temporal_euro(inputs: Path) -> tuple[list[dict], list[dict]]:
    results, fold_rows = [], []
    reference = [_read(budgets._archive_path(inputs, "road-full-e11", fold, 0, "assessment"))
                 for fold in range(FOLDS)]
    _validate_euro([row for fold in reference for row in fold], "temporal BiLSTM")
    for model in ("framewise", "bilstm"):
        if model == "bilstm":
            folds = reference
        else:
            folds = [_read(inputs / "euro-pvi" / "temporal" / "road" / "framewise"
                           / f"fold-{fold:02d}" / "assessment-predictions.npz")
                     for fold in range(FOLDS)]
        _validate_euro([row for fold in folds for row in fold], f"temporal {model}")
        for fold in range(FOLDS):
            evaluation.verify_population(reference[fold], folds[fold],
                                         f"temporal {model} fold {fold}")
        for label_set, binary in (("four_state", False), ("binary", True)):
            current = []
            for fold, tracks in enumerate(folds):
                population = evaluation._task_population(tracks, binary=binary)
                classification = evaluation.classification_metrics(population)
                fixed = evaluation.fixed_coverage(population)
                current.append({"fold": fold, "model": model, "label_set": label_set,
                                "macro_f1": classification["macro_f1"],
                                "error_at_60": fixed["error"], "coverage_at_60": fixed["coverage"],
                                "assessment_weight": fixed["total_weight"],
                                "accepted_weight_at_60": fixed["accepted_weight"],
                                "incorrect_weight_at_60": fixed["incorrect_weight"]})
            pooled = _pooled_folds(folds, current, binary)
            results.append({"model": model, "label_set": label_set, **pooled})
            fold_rows.extend(current)
    return results, fold_rows


def _modality_results(loaded: dict, model: str, budget: int) -> tuple[list[dict], list[dict]]:
    summary, folds = [], []
    for label_set, binary in (("four_state", False), ("binary", True)):
        result = budgets.evaluate_model_budget(loaded, model, budget, binary=binary)
        pooled = result["pooled_oof"]
        cut = pooled["assessment_at_development_cutoff"]
        dev = pooled["development_at_5pct"]
        summary.append({"model": model, "label_set": label_set, "budget": budget,
                        "macro_f1": pooled["macro_f1"],
                        "error_at_60": pooled["error_at_60"],
                        "coverage_at_60": pooled["coverage_at_60"],
                        "fold_error_min": pooled["fold_error_min_max_at_60"][0],
                        "fold_error_max": pooled["fold_error_min_max_at_60"][1],
                        "assessment_coverage_at_5pct": cut["coverage"],
                        "assessment_error_at_5pct": cut["error"],
                        "development_coverage_at_5pct": dev["coverage"],
                        "development_error_at_5pct": dev["error"]})
        folds.extend(result["folds"])
    return summary, folds


def replay_temporal(inputs: Path, output: Path, *, euro_only=False) -> dict:
    """Recompute source and Euro-PVI temporal-context results."""
    inputs, output = Path(inputs), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source = [] if euro_only else _source_rows(inputs, "temporal", ("framewise", "bilstm"))
    euro, folds = _temporal_euro(inputs)
    write_rows(output / "table-2-temporal.csv", [
        {"population": row["source"], "model": row["model"], "metric": "macro_f1",
         "four_state": row["four_state_macro_f1"], "binary": row["binary_macro_f1"]}
        for row in source
    ] + [
        {"population": "euro-pvi", "model": row["model"], "metric": "error_at_60",
         "four_state": row["error_at_60"], "binary": binary["error_at_60"]}
        for row, binary in zip(euro[::2], euro[1::2], strict=True)
    ])
    supplement = output / "supplement"
    supplement.mkdir(exist_ok=True)
    write_rows(supplement / "temporal-euro-pvi-folds.csv", folds)
    report = {"units": "metrics are fractions in [0, 1]", "source": source, "euro_pvi": euro}
    (output / "temporal-summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def replay_modalities(inputs: Path, output: Path, *, euro_only=False) -> dict:
    """Recompute source and Euro-PVI sensor results without model fitting."""
    inputs, output = Path(inputs), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    models = ("track", "track-rgb", "track-lidar", "full")
    source = [] if euro_only else _source_rows(inputs, "modalities", models)
    summaries, folds = [], []
    for budget in (0, 100):
        archive_names = {"full": "road-full-e11", "track-rgb": "modalities/track-rgb",
                         "track-lidar": "modalities/track-lidar"}
        loaded = {}
        pairs = {model: _load_pairs(inputs, archive, budget) for model, archive in archive_names.items()}
        reference = pairs["full"]
        for model, model_pairs in pairs.items():
            for fold in range(FOLDS):
                for split in (0, 1):
                    evaluation.verify_population(reference[fold][split], model_pairs[fold][split],
                                                 f"{model} fold {fold} budget {budget}")
        pairs["equal-average"] = _equal_average(pairs["track-rgb"], pairs["track-lidar"])
        if budget == 0:
            pairs["track-only"] = _track_only_pairs(inputs, reference)
        else:
            pairs["learned-fusion"] = _load_pairs(inputs, "modalities/learned-fusion", budget)
            for fold in range(FOLDS):
                for split in (0, 1):
                    evaluation.verify_population(reference[fold][split], pairs["learned-fusion"][fold][split],
                                                 f"learned fusion fold {fold} budget {budget}")
        for model, model_pairs in pairs.items():
            loaded.update({(model, fold, budget): pair for fold, pair in model_pairs.items()})
        for model in pairs:
            rows, fold_rows = _modality_results(loaded, model, budget)
            summaries.extend(rows)
            folds.extend(fold_rows)
    euro = {(row["model"], row["label_set"]): row for row in summaries if row["budget"] == 0}
    table = []
    road = {row["model"]: row["four_state_macro_f1"] for row in source if row["source"] == "road-waymo"}
    for name in models:
        model = "track-only" if name == "track" else name
        four = euro[model, "four_state"]
        table.append({"model": name, "road_validation_macro_f1": None if euro_only else road[name],
                      "euro_pvi_macro_f1": four["macro_f1"], "four_state_error_at_60": four["error_at_60"],
                      "binary_error_at_60": euro[model, "binary"]["error_at_60"]})
    write_rows(output / "table-3-modalities.csv", table)
    supplement = output / "supplement"
    supplement.mkdir(exist_ok=True)
    if source:
        write_rows(supplement / "modality-source.csv", source)
    write_rows(supplement / "modality-euro-pvi.csv", summaries)
    write_rows(supplement / "modality-euro-pvi-folds.csv", folds)
    report = {"units": "metrics are fractions in [0, 1]", "source": source, "euro_pvi": summaries}
    (output / "modality-summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
