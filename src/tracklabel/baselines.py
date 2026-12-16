"""Re-score the archived zero-shot Qwen logits and adapted rule counts."""

from collections import defaultdict
import json

import numpy as np

from . import evaluation
from .budgets import FOLDS, _archive_path
from .timing import write_rows
from .workload import _ltt_cutoff


COUNT_FIELDS = ("total", "accepted", "error", "true_crossing", "predicted_crossing", "correct_crossing")
METHODS = ("Adapted Tsiakas rule", "Qwen3-VL-8B-Instruct", "Original ROAD-Waymo head")


def _counts(population, accepted):
    weights = population["weights"]
    crossing = population["targets"] == 1
    predicted_crossing = accepted & (population["predicted"] == 1)
    wrong = population["predicted"] != population["targets"]
    return dict(zip(COUNT_FIELDS, map(float, (
        weights.sum(), weights[accepted].sum(), weights[accepted & wrong].sum(),
        weights[crossing].sum(), weights[predicted_crossing].sum(), weights[crossing & predicted_crossing].sum(),
    )), strict=True))


def _metrics(counts):
    ratios = (("coverage", "accepted", "total"), ("error", "error", "accepted"),
              ("crossing_precision", "correct_crossing", "predicted_crossing"),
              ("crossing_recall", "correct_crossing", "true_crossing"))
    return {f"{name}_pct": 100 * counts[num] / counts[denom] if counts[denom] else None
            for name, num, denom in ratios}


def _qwen_folds(inputs, road_folds):
    tracks = evaluation.load_predictions(inputs / "baselines/qwen.npz")
    evaluation.verify_population([row for fold in road_folds for row in fold], tracks, "Qwen/ROAD")
    by_locator = {row["locator"]: row for row in tracks}
    return [[by_locator[row["locator"]] for row in fold] for fold in road_folds]


def qwen_at_60(inputs, qwen_folds=None):
    if qwen_folds is None:
        qwen_folds = _qwen_folds(inputs, _road_folds(inputs))
    return {
        label: evaluation.pooled_risk([
            evaluation.fixed_coverage(evaluation._task_population(fold, binary, binary_from_logits=binary))
            for fold in qwen_folds
        ])["error"]
        for label, binary in (("four_state", False), ("binary", True))
    }


def _road_folds(inputs):
    return [evaluation.load_predictions(_archive_path(inputs, "road-full-e11", fold, 0, "assessment"))
            for fold in range(FOLDS)]


def replay_baselines(inputs, output):
    rule = json.loads((inputs / "baselines/tsiakas-five-folds.json").read_text())["folds"]
    road_folds = _road_folds(inputs)
    qwen_folds = _qwen_folds(inputs, road_folds)
    pooled = {method: dict.fromkeys(COUNT_FIELDS, 0.) for method in METHODS}
    fold_rows, qwen_rows = [], []
    qwen_ltt, qwen_empirical = defaultdict(list), defaultdict(list)
    for fold, (rule_row, road, qwen) in enumerate(zip(rule, road_folds, qwen_folds, strict=True)):
        rule_counts = rule_row["counts"]["rule"]
        if int(rule_row.get("fold", fold)) != fold or len(road) != 200 or not np.isclose(rule_counts["total"], len(road)):
            raise ValueError(f"Tsiakas counts do not match assessment fold {fold}")
        target = rule_counts["accepted"] / rule_counts["total"]
        qwen_bin = evaluation._task_population(qwen, True, binary_from_logits=True)
        road_bin = evaluation._task_population(road, True)
        rows = [rule_counts]
        for population in (qwen_bin, road_bin):
            threshold = evaluation.fixed_coverage(population, target)["threshold"]
            rows.append(_counts(population, population["scores"] >= threshold))
        for method, counts in zip(METHODS, rows, strict=True):
            for name in COUNT_FIELDS:
                pooled[method][name] += counts[name]
            fold_rows.append({"fold": fold, "method": method, "target_coverage_pct": 100 * target,
                              **_metrics(counts)})
        development = qwen_folds[(fold + 1) % FOLDS]
        for label, binary in (("four_state", False), ("binary", True)):
            dev = evaluation._task_population(development, binary, binary_from_logits=binary)
            eval_pop = qwen_bin if binary else evaluation._task_population(qwen)
            threshold, _ = _ltt_cutoff(development, dev)
            ltt = evaluation.apply_cutoff(eval_pop, threshold, threshold is None)
            empirical, reject_all, _ = evaluation.calibrated_cutoff(dev)
            qwen_ltt[label].append(ltt)
            qwen_empirical[label].append(evaluation.apply_cutoff(eval_pop, empirical, reject_all))
            qwen_rows.append({"fold": fold, "label_set": label, "ltt_threshold": threshold,
                              "error_at_60": evaluation.fixed_coverage(eval_pop)["error"],
                              "macro_f1": evaluation.classification_metrics(eval_pop)["macro_f1"],
                              "strictest_validation_error": evaluation.apply_cutoff(dev, .99, False)["error"],
                              **ltt})
    write_rows(output / "table-3-baselines.csv", [{"method": method, **_metrics(counts)}
                                                  for method, counts in pooled.items()])
    details = output / "supplement"
    details.mkdir(exist_ok=True)
    write_rows(details / "baseline-folds.csv", fold_rows)
    write_rows(details / "qwen-folds.csv", qwen_rows)
    qwen_errors = qwen_at_60(inputs, qwen_folds)
    all_qwen = [row for fold in qwen_folds for row in fold]
    qwen_summary = []
    for label, binary in (("four_state", False), ("binary", True)):
        population = evaluation._task_population(all_qwen, binary, binary_from_logits=binary)
        empirical = evaluation.pooled_risk(qwen_empirical[label])
        ltt = evaluation.pooled_risk(qwen_ltt[label])
        qwen_summary.append({
            "label_set": label, "macro_f1": evaluation.classification_metrics(population)["macro_f1"],
            "error_at_60": qwen_errors[label],
            "empirical_coverage": empirical["coverage"], "empirical_error": empirical["error"],
            "ltt_coverage": ltt["coverage"], "ltt_error": ltt["error"],
        })
    write_rows(details / "qwen-summary.csv", qwen_summary)
    (details / "qwen-error-at-60.json").write_text(json.dumps(qwen_errors, indent=2) + "\n")
    return qwen_errors
