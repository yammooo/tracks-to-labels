"""Replay the external Euro-PVI baselines from portable saved predictions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import budgets, evaluation, timing, workload


FOLDS = 5
ROAD_MODEL = "road-full-e11"
RULE_COUNTS = Path("baselines/tsiakas-five-folds.json")
QWEN_PREDICTIONS = Path("baselines/qwen.npz")
QWEN_REPORT = Path("qwen-report.json")


def _load_road_folds(inputs: Path) -> list[list[dict]]:
    folds = [_load_road_fold(budgets._archive_path(inputs, ROAD_MODEL, fold, 0, "assessment"), fold)
             for fold in range(FOLDS)]
    all_tracks = [row for fold in folds for row in fold]
    if len(all_tracks) != 1000 or len({row["locator"] for row in all_tracks}) != 1000:
        raise ValueError("ROAD assessment archives must contain 1,000 unique tracks across five folds")
    return folds


def _load_road_fold(path: Path, fold: int) -> list[dict]:
    rows = evaluation.load_predictions(path)
    if len(rows) != 200:
        raise ValueError(f"Expected 200 ROAD tracks in fold {fold}, found {len(rows)}")
    return rows


def _load_rule_counts(path: Path) -> list[dict]:
    record = json.loads(path.read_text())
    folds = record.get("folds")
    if not isinstance(folds, list) or len(folds) != FOLDS:
        raise ValueError(f"Expected five saved Tsiakas folds in {path}")
    normalized = []
    for index, row in enumerate(folds):
        if "fold" in row and int(row["fold"]) != index:
            raise ValueError(f"Unexpected Tsiakas fold order at index {index}")
        counts = row.get("counts", {}).get("rule")
        required = {"total", "accepted", "error", "true_crossing", "predicted_crossing", "correct_crossing"}
        if not isinstance(counts, dict) or required.difference(counts):
            raise ValueError(f"Saved Tsiakas counts are incomplete for fold {index}")
        values = {key: float(counts[key]) for key in required}
        if (not all(np.isfinite(value) for value in values.values())
                or values["total"] <= 0 or values["accepted"] < 0
                or values["accepted"] > values["total"] + 1e-8
                or values["error"] < 0 or values["error"] > values["accepted"] + 1e-8
                or values["true_crossing"] < 0 or values["predicted_crossing"] < 0
                or values["correct_crossing"] < 0
                or values["correct_crossing"] > min(values["true_crossing"], values["predicted_crossing"]) + 1e-8):
            raise ValueError(f"Invalid saved Tsiakas counts for fold {index}")
        normalized.append(values)
    if not np.isclose(sum(row["total"] for row in normalized), 1000.):
        raise ValueError("Saved Tsiakas folds must cover 1,000 track-weight units")
    if any(not np.isclose(row["total"], 200.) for row in normalized):
        raise ValueError("Each saved Tsiakas fold must cover 200 track-weight units")
    return normalized


def _paired_qwen_folds(qwen: list[dict], road_folds: list[list[dict]]) -> list[list[dict]]:
    qwen_by_locator = {row["locator"]: row for row in qwen}
    if len(qwen_by_locator) != len(qwen):
        raise ValueError("Qwen predictions contain duplicate track locators")
    road_rows = [row for fold in road_folds for row in fold]
    evaluation.verify_population(road_rows, qwen, "Qwen and ROAD baseline population")
    return [[qwen_by_locator[row["locator"]] for row in fold] for fold in road_folds]


def _binary_counts(population: dict, accepted: np.ndarray) -> dict:
    accepted = np.asarray(accepted, dtype=bool)
    weights = population["weights"]
    targets = population["targets"]
    predicted = population["predicted"]
    crossing = targets == 1
    predicted_crossing = accepted & (predicted == 1)
    return {
        "total": float(weights.sum()),
        "accepted": float(weights[accepted].sum()),
        "error": float(weights[accepted & (predicted != targets)].sum()),
        "true_crossing": float(weights[crossing].sum()),
        "predicted_crossing": float(weights[predicted_crossing].sum()),
        "correct_crossing": float(weights[predicted_crossing & crossing].sum()),
    }


def _count_metrics(counts: dict) -> dict:
    def ratio(numerator: str, denominator: str) -> float | None:
        value = counts[denominator]
        return counts[numerator] / value if value else None

    return {
        "coverage": ratio("accepted", "total"),
        "error": ratio("error", "accepted"),
        "crossing_precision": ratio("correct_crossing", "predicted_crossing"),
        "crossing_recall": ratio("correct_crossing", "true_crossing"),
    }


def _accepted(population: dict, threshold: float) -> np.ndarray:
    return population["scores"] >= threshold


def _sum_counts(rows: list[dict]) -> dict:
    return {key: float(sum(row[key] for row in rows)) for key in rows[0]}


def _percent(value: float | None) -> float | None:
    return None if value is None else 100. * value


def _percent_metrics(metrics: dict) -> dict:
    return {key: _percent(value) for key, value in metrics.items()}


def _matched_binary(fold_tracks: dict[str, list[list[dict]]], rule_counts: list[dict]) -> tuple[list[dict], dict]:
    fold_rows = []
    pooled_counts = {method: [] for method in ("Tsiakas rule", "Qwen3-VL-8B-Instruct", "Original ROAD-Waymo head")}

    for fold in range(FOLDS):
        rule = rule_counts[fold]
        target_coverage = rule["accepted"] / rule["total"]
        rule_metrics = _count_metrics(rule)
        pooled_counts["Tsiakas rule"].append(rule)
        fold_rows.append({"fold": fold, "method": "Tsiakas rule", "target_coverage": target_coverage,
                          **rule_metrics, **{f"{key}_weight": value for key, value in rule.items()}})

        for method, tracks in (("Qwen3-VL-8B-Instruct", fold_tracks["qwen"][fold]),
                               ("Original ROAD-Waymo head", fold_tracks["road"][fold])):
            population = evaluation._task_population(
                tracks, binary=True, binary_from_logits=(method == "Qwen3-VL-8B-Instruct"))
            selected = evaluation.fixed_coverage(population, target=target_coverage)
            accepted = _accepted(population, selected["threshold"])
            counts = _binary_counts(population, accepted)
            pooled_counts[method].append(counts)
            fold_rows.append({"fold": fold, "method": method, "target_coverage": target_coverage,
                              **_count_metrics(counts), "threshold": selected["threshold"],
                              **{f"{key}_weight": value for key, value in counts.items()}})

    pooled = {method: _count_metrics(_sum_counts(rows)) for method, rows in pooled_counts.items()}
    return fold_rows, pooled


def _supplement_metrics(qwen_folds: list[list[dict]]) -> tuple[list[dict], list[dict], dict]:
    # Each assessment fold uses the next fold as its 200-track development set.
    loaded = {("qwen", fold, 0): (qwen_folds[(fold + 1) % FOLDS], qwen_folds[fold])
              for fold in range(FOLDS)}
    rows, fold_rows, details = [], [], {}
    for label_set, binary in (("Four-state", False), ("Binary crossing", True)):
        replay = budgets.evaluate_model_budget(loaded, "qwen", 0, binary=binary,
                                               binary_from_logits=binary)
        pooled = replay["pooled_oof"]
        ltt_folds, first_step_folds = [], []
        for fold in range(FOLDS):
            development, assessment = loaded[("qwen", fold, 0)]
            dev_population = evaluation._task_population(
                development, binary=binary, binary_from_logits=binary)
            first_step_folds.append(evaluation._risk(dev_population, dev_population["scores"] >= .99))
            threshold, group_count = workload._ltt_cutoff(development, dev_population)
            test_population = evaluation._task_population(
                assessment, binary=binary, binary_from_logits=binary)
            risk = evaluation.apply_cutoff(test_population, threshold, threshold is None)
            ltt_folds.append({"fold": fold, "threshold": threshold, "validation_groups": group_count,
                              "assessment": risk})
        ltt_pooled = evaluation.pooled_risk([row["assessment"] for row in ltt_folds])
        first_step_pooled = evaluation.pooled_risk(first_step_folds)
        row = {
            "label_set": label_set,
            "macro_f1_full_pct": _percent(pooled["macro_f1"]),
            "error_at_60_pct": _percent(pooled["error_at_60"]),
            "fold_error_min_at_60_pct": _percent(pooled["fold_error_min_max_at_60"][0]),
            "fold_error_max_at_60_pct": _percent(pooled["fold_error_min_max_at_60"][1]),
            "coverage_at_5pct_target_pct": _percent(
                pooled["assessment_at_development_cutoff"]["coverage"]),
            "error_at_5pct_target_pct": _percent(
                pooled["assessment_at_development_cutoff"]["error"]),
            "ltt_first_099_validation_coverage_pct": _percent(first_step_pooled["coverage"]),
            "ltt_first_099_validation_error_pct": _percent(first_step_pooled["error"]),
            "ltt_coverage_pct": _percent(ltt_pooled["coverage"]),
            "ltt_reject_all_folds": sum(item["threshold"] is None for item in ltt_folds),
        }
        rows.append(row)
        for fold, result in zip(replay["folds"], ltt_folds, strict=True):
            fold_rows.append({
                "label_set": label_set,
                "fold": fold["fold"],
                "error_at_60_pct": _percent(fold["error_at_60"]),
                "development_coverage_at_5pct_target_pct": _percent(fold["development_coverage"]),
                "development_error_at_5pct_target_pct": _percent(fold["development_error"]),
                "assessment_coverage_at_5pct_target_pct": _percent(
                    fold["assessment_coverage_at_cutoff"]),
                "assessment_error_at_5pct_target_pct": _percent(
                    fold["assessment_error_at_cutoff"]),
                "ltt_first_099_validation_coverage_pct": _percent(first_step_folds[fold["fold"]]["coverage"]),
                "ltt_first_099_validation_error_pct": _percent(first_step_folds[fold["fold"]]["error"]),
                "ltt_threshold": result["threshold"],
                "ltt_coverage_pct": _percent(result["assessment"]["coverage"]),
                "ltt_error_pct": _percent(result["assessment"]["error"]),
            })
        details[label_set] = {
            "budget_replay": replay,
            "ltt": {"pooled": ltt_pooled, "folds": ltt_folds},
            "ltt_first_099_validation": {"pooled": first_step_pooled, "folds": first_step_folds},
        }
    return rows, fold_rows, details


def replay_baselines(inputs: Path, output: Path) -> dict:
    """Replay matched binary baselines and the Qwen supplement.

    Expected inputs are the portable `euro-pvi/road-full-e11/...` assessment
    predictions, `baselines/qwen.npz`, and the saved Tsiakas fold-count JSON.
    """
    inputs, output = Path(inputs), Path(output)
    road_folds = _load_road_folds(inputs)
    qwen = evaluation.load_predictions(inputs / QWEN_PREDICTIONS)
    qwen_folds = _paired_qwen_folds(qwen, road_folds)
    rule_counts = _load_rule_counts(inputs / RULE_COUNTS)
    fold_tracks = {"road": road_folds, "qwen": qwen_folds}

    matched_folds, matched_pooled = _matched_binary(fold_tracks, rule_counts)
    supplement_rows, supplement_fold_rows, supplement_details = _supplement_metrics(qwen_folds)
    output.mkdir(parents=True, exist_ok=True)
    target_coverage = (sum(row["accepted"] for row in rule_counts)
                       / sum(row["total"] for row in rule_counts))
    main_rows = [{"method": method, "coverage_target_pct": _percent(target_coverage),
                  **{f"{key}_pct": value for key, value in _percent_metrics(metrics).items()}}
                 for method, metrics in matched_pooled.items()]
    timing.write_rows(output / "baseline-main.csv", main_rows)
    timing.write_rows(output / "baseline-folds.csv", [
        {"fold": row["fold"], "method": row["method"],
         "target_coverage_pct": _percent(row["target_coverage"]),
         **{f"{key}_pct": _percent(row[key]) for key in
            ("coverage", "error", "crossing_precision", "crossing_recall")},
         "threshold": row.get("threshold")}
        for row in matched_folds])
    timing.write_rows(output / "baseline-supplement-g.csv", supplement_rows)
    timing.write_rows(output / "baseline-supplement-g-folds.csv", supplement_fold_rows)

    qwen_metadata = None
    report_path = inputs / QWEN_REPORT
    if report_path.exists():
        report = json.loads(report_path.read_text())
        identity = report.get("identity", {})
        protocol = report.get("protocol", {})
        qwen_metadata = {
            "identity": {key: identity[key] for key in
                         ("model", "model_revision", "prompt_contract", "fold_plan_sha256")
                         if key in identity},
            "protocol": {key: protocol[key] for key in
                         ("tracks", "gt_timesteps", "cutoff_rule", "binary", "ltt")
                         if key in protocol},
        }
    result = {
        "matched_binary": {"pooled": matched_pooled, "folds": matched_folds},
        "supplement_g": supplement_details,
        "qwen_report_metadata": qwen_metadata,
    }
    (output / "baseline-results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
