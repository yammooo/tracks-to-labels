"""Score Euro-PVI prediction archives with the paper's five-fold protocol."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

from tracklabel.budgets import evaluate_model_budget
from tracklabel.evaluation import (
    ERROR_TARGET,
    _task_population,
    apply_cutoff,
    load_predictions,
    pooled_risk,
    save_predictions,
    verify_population,
)
from tracklabel.inference import fold_groups
from tracklabel.workload import _ltt_cutoff, _review_counts


def evaluate_archive(predictions_path: Path, fold_plan_path: Path, output: Path) -> dict:
    rows = load_predictions(predictions_path)
    folds, by_sequence = fold_groups(fold_plan_path)
    model_names = {row.get("model") for row in rows if row.get("model")}
    if len(model_names) > 1:
        raise ValueError("Prediction archive contains more than one model")
    model = next(iter(model_names), "custom")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Preserving existing evaluation output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    loaded = {}
    assessment_ids = set()
    for descriptor in folds:
        fold = descriptor["evaluation_fold"]
        validation = set(descriptor["validation_groups"])
        assessment = set(descriptor["evaluation_groups"])
        if validation & assessment:
            raise ValueError(f"Validation and assessment groups overlap in fold {fold}")
        development_rows = [row for row in rows if row["group"] in validation]
        assessment_rows = [row for row in rows if row["group"] in assessment]
        if len(development_rows) != 200 or len(assessment_rows) != 200:
            raise ValueError(f"Expected 200 development and assessment tracks in fold {fold}")
        for row in development_rows + assessment_rows:
            if row.get("sequence") not in by_sequence or row["group"] != by_sequence[row["sequence"]]:
                raise ValueError(f"Track {row['locator']} does not match the saved sequence fold assignment")
        ids = {row["locator"] for row in assessment_rows}
        if assessment_ids & ids:
            raise ValueError("A track appears in more than one assessment fold")
        assessment_ids.update(ids)
        folder = output / f"fold-{fold:02d}"
        save_predictions(folder / "development-predictions.npz", development_rows)
        save_predictions(folder / "assessment-predictions.npz", assessment_rows)
        loaded[model, fold, 0] = (development_rows, assessment_rows)

    for fold in range(5):
        verify_population(loaded[model, fold, 0][0], loaded[model, (fold + 1) % 5, 0][1],
                          f"fold {fold} development/next assessment")

    if len(rows) != 1000 or len({row["locator"] for row in rows}) != 1000 or len(assessment_ids) != 1000:
        raise ValueError("Expected each of the 1,000 Euro-PVI tracks exactly once")

    metrics = {name: evaluate_model_budget(loaded, model, 0, binary=binary)
               for name, binary in (("four_state", False), ("binary", True))}
    ltt = _evaluate_ltt(loaded, model)
    report = {
        "predictions": str(predictions_path.resolve()),
        "fold_plan": str(fold_plan_path.resolve()),
        "tracks": len(rows),
        "development_tracks_per_fold": 200,
        "assessment_tracks_per_fold": 200,
        "model": model,
        "metrics": metrics,
        "ltt": ltt,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    _write_csv(output / "metrics.csv", metrics)
    _write_ltt_csv(output / "ltt.csv", ltt)
    return report


def _evaluate_ltt(loaded: dict, model: str) -> dict:
    results = {}
    for label_set, binary in (("four_state", False), ("binary", True)):
        folds = []
        all_skipped_errors = []
        for fold in range(5):
            development, assessment = loaded[model, fold, 0]
            threshold, group_count = _ltt_cutoff(development, _task_population(development, binary))
            test_population = _task_population(assessment, binary)
            accepted = apply_cutoff(test_population, threshold, threshold is None)
            counts, skipped_errors, _ = _review_counts(assessment, threshold, binary)
            all_skipped_errors.extend(skipped_errors)
            folds.append({
                "fold": fold,
                "threshold": threshold,
                "development_groups": group_count,
                "assessment": accepted,
                **counts,
                "skipped_track_error": fmean(skipped_errors) if skipped_errors else None,
            })
        pooled = pooled_risk([row["assessment"] for row in folds])
        results[label_set] = {
            "folds": folds,
            "pooled": pooled,
            "folds_at_or_below_5pct": sum(
                row["assessment"]["error"] is not None
                and row["assessment"]["error"] <= ERROR_TARGET for row in folds
            ),
            "skip_tracks": sum(row["skip_tracks"] for row in folds),
            "partial_tracks": sum(row["partial_tracks"] for row in folds),
            "blank_tracks": sum(row["blank_tracks"] for row in folds),
            "skipped_track_error": fmean(all_skipped_errors) if all_skipped_errors else None,
        }
    return results


def _write_csv(path: Path, metrics: dict) -> None:
    rows = []
    for label_set, result in metrics.items():
        pooled = result["pooled_oof"]
        rows.append({
            "scope": "pooled_oof", "label_set": label_set,
            "macro_f1": pooled["macro_f1"], "error_at_60": pooled["error_at_60"],
            "coverage_at_60": pooled["coverage_at_60"],
            "coverage_at_validation_5pct": pooled["assessment_at_development_cutoff"]["coverage"],
            "error_at_validation_5pct": pooled["assessment_at_development_cutoff"]["error"],
        })
        rows.extend({
            "scope": f"fold_{row['fold']}", "label_set": label_set,
            "macro_f1": row["macro_f1"], "error_at_60": row["error_at_60"],
            "coverage_at_60": row["coverage_at_60"],
            "coverage_at_validation_5pct": row["assessment_coverage_at_cutoff"],
            "error_at_validation_5pct": row["assessment_error_at_cutoff"],
        } for row in result["folds"])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_ltt_csv(path: Path, results: dict) -> None:
    rows = []
    for label_set, result in results.items():
        pooled = result["pooled"]
        rows.append({
            "scope": "pooled_oof", "label_set": label_set, "threshold": "",
            "coverage": pooled["coverage"], "error": pooled["error"],
            "skip_tracks": result["skip_tracks"], "partial_tracks": result["partial_tracks"],
            "blank_tracks": result["blank_tracks"], "skipped_track_error": result["skipped_track_error"],
        })
        rows.extend({
            "scope": f"fold_{row['fold']}", "label_set": label_set,
            "threshold": row["threshold"], "coverage": row["assessment"]["coverage"],
            "error": row["assessment"]["error"], "skip_tracks": row["skip_tracks"],
            "partial_tracks": row["partial_tracks"], "blank_tracks": row["blank_tracks"],
            "skipped_track_error": row["skipped_track_error"],
        } for row in result["folds"])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--fold-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_archive(args.predictions, args.fold_plan, args.output)
    for label_set, metrics in result["metrics"].items():
        pooled = metrics["pooled_oof"]
        selected = pooled["assessment_at_development_cutoff"]
        print(f"{label_set}: macro-F1 {pooled['macro_f1']:.4f}, error@60% {pooled['error_at_60']:.4f}, "
              f"coverage at calibrated 5% {selected['coverage']:.4f}, observed error {selected['error']}")
        ltt = result["ltt"][label_set]
        print(f"{label_set} LTT: coverage {ltt['pooled']['coverage']:.4f}, "
              f"observed error {ltt['pooled']['error']}, skipped tracks {ltt['skip_tracks']}")


if __name__ == "__main__":
    main()
