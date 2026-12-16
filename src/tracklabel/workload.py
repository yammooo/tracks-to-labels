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
    skipped = set()
    for row in tracks:
        probabilities = evaluation._task_probabilities(row["logits"], binary)
        accepted = (probabilities.max(axis=1) >= threshold if threshold is not None
                    else np.zeros(len(probabilities), dtype=bool))
        if accepted.all():
            counts["skip_tracks"] += 1
            skipped.add(row["locator"])
            valid = row["gt_valid"]
            targets = (row["targets"] == 3) if binary else row["targets"]
            skipped_errors.append(float(np.mean(probabilities[valid].argmax(axis=1) != targets[valid])))
        elif accepted.any():
            counts["partial_tracks"] += 1
        else:
            counts["blank_tracks"] += 1
    return counts, skipped_errors, skipped


def replay_workload(inputs, output):
    pairs = []
    for fold in range(FOLDS):
        paths = [_archive_path(inputs, "road-full-e11", fold, 0, split)
                 for split in ("development", "assessment")]
        pairs.append(tuple(evaluation.load_predictions(path) for path in paths))

    report = {}
    table = []
    confusion = np.zeros((4, 4))
    accepted_confusion = np.zeros((4, 4))
    skipped_by_task = {}
    for label, binary in (("four_state", False), ("binary", True)):
        details = []
        skipped_errors = []
        skipped_tracks = set()
        for fold, (development, assessment) in enumerate(pairs):
            threshold, groups = _ltt_cutoff(development, evaluation._task_population(development, binary))
            test = evaluation._task_population(assessment, binary)
            decision = evaluation.apply_cutoff(test, threshold, threshold is None)
            counts, skip_errors, skipped = _review_counts(assessment, threshold, binary)
            skipped_errors.extend(skip_errors)
            skipped_tracks.update(skipped)
            if not binary:
                accepted = (test["scores"] >= threshold if threshold is not None
                            else np.zeros(len(test["scores"]), dtype=bool))
                confusion += evaluation._confusion(test)
                accepted_confusion += evaluation._confusion(test, accepted)
            details.append({"fold": fold, "validation_groups": groups, "threshold": threshold,
                            "assessment": decision, **counts})
        risk = evaluation.pooled_risk([row["assessment"] for row in details])
        skipped_by_task[label] = skipped_tracks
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
    write_rows(output / "workload.csv", table)

    waiting_tracks = [
        row for _, assessment in pairs for row in assessment
        if (row["targets"][row["gt_valid"]] == 2).any()
    ]
    locators = {row["locator"] for row in waiting_tracks}
    write_rows(output / "waiting-to-cross.csv", [{
        "tracks_with_waiting": len(waiting_tracks),
        "binary_skipped_tracks": len(locators & skipped_by_task["binary"]),
        "four_state_skipped_tracks": len(locators & skipped_by_task["four_state"]),
        "tracks_without_reference_crossing": sum(
            not (row["targets"][row["gt_valid"]] == 3).any() for row in waiting_tracks
        ),
        "waiting_correctly_accepted_weight": accepted_confusion[2, 2],
    }])
    supplement = output / "supplement"
    supplement.mkdir(exist_ok=True)
    class_rows = []
    for index, name in enumerate(evaluation.FOUR_STATE_NAMES):
        true_weight = confusion[index, :].sum()
        predicted_weight = accepted_confusion[:, index].sum()
        correct = accepted_confusion[index, index]
        class_rows.append({
            "class": name,
            "coverage": accepted_confusion[index, :].sum() / true_weight if true_weight else None,
            "precision": correct / predicted_weight if predicted_weight else None,
            "correctly_accepted": correct / true_weight if true_weight else None,
        })
    write_rows(supplement / "ltt-per-class.csv", class_rows)
