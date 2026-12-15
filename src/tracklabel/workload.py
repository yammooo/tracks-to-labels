"""Replay the timestamp-group Learn then Test rule and review workload."""

import json

import numpy as np
from scipy.special import stdtr

from . import evaluation
from .budgets import FOLDS, _archive_path
from .timing import write_rows


def _ltt_cutoff(tracks, population):
    _, track_groups = np.unique([row["group"] for row in tracks], return_inverse=True)
    groups = track_groups[population["track"]]
    weights = population["weights"]
    wrong = population["predicted"] != population["targets"]
    group_count = int(groups.max()) + 1
    selected = None
    for level in range(99, 49, -1):
        threshold = level / 100
        accepted = population["scores"] >= threshold
        group_accept = np.bincount(groups, weights=weights * accepted, minlength=group_count)
        group_error = np.bincount(groups, weights=weights * accepted * wrong, minlength=group_count)
        margin = group_error - evaluation.ERROR_TARGET * group_accept
        std = margin.std(ddof=1) if group_count > 1 else 0
        if not std:
            break
        pvalue = stdtr(group_count - 1, margin.mean() * np.sqrt(group_count) / std)
        if not pvalue < .05:
            break
        selected = threshold
    return selected, group_count


def _review_counts(tracks, threshold, binary):
    counts = dict.fromkeys(("skip_tracks", "partial_tracks", "blank_tracks"), 0)
    skipped_errors = []
    for row in tracks:
        probabilities = evaluation._task_probabilities(row["logits"], binary)
        accepted = (probabilities.max(axis=1) >= threshold if threshold is not None
                    else np.zeros(len(probabilities), dtype=bool))
        if accepted.all():
            counts["skip_tracks"] += 1
            valid = row["gt_valid"]
            targets = (row["targets"] == 3) if binary else row["targets"]
            skipped_errors.append(float(np.mean(probabilities[valid].argmax(axis=1) != targets[valid])))
        elif accepted.any():
            counts["partial_tracks"] += 1
        else:
            counts["blank_tracks"] += 1
    return counts, skipped_errors


def replay_workload(inputs, output):
    pairs = []
    for fold in range(FOLDS):
        paths = [_archive_path(inputs, "road-full-e11", fold, 0, split)
                 for split in ("development", "assessment")]
        pairs.append(tuple(evaluation.load_predictions(path) for path in paths))

    report = {}
    table = []
    for label, binary in (("four_state", False), ("binary", True)):
        details = []
        skipped_errors = []
        for fold, (development, assessment) in enumerate(pairs):
            threshold, groups = _ltt_cutoff(development, evaluation._task_population(development, binary))
            test = evaluation._task_population(assessment, binary)
            decision = evaluation.apply_cutoff(test, threshold, threshold is None)
            counts, skip_errors = _review_counts(assessment, threshold, binary)
            skipped_errors.extend(skip_errors)
            details.append({"fold": fold, "validation_groups": groups, "threshold": threshold,
                            "assessment": decision, **counts})
        risk = evaluation.pooled_risk([row["assessment"] for row in details])
        report[label] = {"folds": details, "pooled": risk}
        table.append({
            "label_set": label, "coverage": risk["coverage"], "error": risk["error"],
            "folds_at_or_below_5pct": sum(row["assessment"]["error"] is not None
                                        and row["assessment"]["error"] <= evaluation.ERROR_TARGET
                                        for row in details),
            **{name: sum(row[name] for row in details)
               for name in ("skip_tracks", "partial_tracks", "blank_tracks")},
            "skip_error": float(np.mean(skipped_errors)) if skipped_errors else None,
        })
    (output / "review-workload.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_rows(output / "review-workload.csv", table)
