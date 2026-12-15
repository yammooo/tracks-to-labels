"""Replay the five-fold Euro-PVI fitting-budget results from saved predictions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import evaluation


MODELS = (
    ("road-full-e11", "ROAD-Waymo", "o", "-", "#18688c"),
    ("loki-full-e8", "LOKI", "s", "--", "#a45019"),
    ("joint-plain-e6", "Joint", "^", ":", "#76549b"),
    ("road-loki-mean", "ROAD + LOKI mean", "D", "-.", "#218c75"),
)
BUDGETS = (0, 25, 50, 100, 250)
FOLDS = 5


def _archive_path(input_dir: Path, model: str, fold: int, budget: int, split: str) -> Path:
    folder = Path(input_dir) / "euro-pvi" / model / f"fold-{fold:02d}" / f"budget-{budget:04d}-draw-{fold:02d}"
    return folder / f"{split}-predictions.npz"


def _load_all(input_dir: Path) -> dict:
    loaded = {}
    for model, *_ in MODELS:
        for fold in range(FOLDS):
            for budget in BUDGETS:
                development = evaluation.load_predictions(_archive_path(input_dir, model, fold, budget, "development"))
                assessment = evaluation.load_predictions(_archive_path(input_dir, model, fold, budget, "assessment"))
                if len(development) != 200 or len(assessment) != 200:
                    raise ValueError(f"Expected 200 development and assessment tracks for {model} fold {fold} budget {budget}")
                dev_groups = {row["group"] for row in development}
                assessment_groups = {row["group"] for row in assessment}
                if dev_groups & assessment_groups:
                    raise ValueError(f"Development and assessment groups overlap for {model} fold {fold}")
                key = (model, fold, budget)
                loaded[key] = (development, assessment)
                reference_model = MODELS[0][0]
                if model != reference_model:
                    reference = loaded[(reference_model, fold, budget)]
                    evaluation.verify_population(reference[0], development,
                        f"{model} fold {fold} budget {budget} development")
                    evaluation.verify_population(reference[1], assessment,
                        f"{model} fold {fold} budget {budget} assessment")

    # Each rotation's development fold is the next rotation's held-out fold.
    for model, *_ in MODELS:
        for budget in BUDGETS:
            for fold in range(FOLDS):
                development = loaded[(model, fold, budget)][0]
                next_assessment = loaded[(model, (fold + 1) % FOLDS, budget)][1]
                evaluation.verify_population(development, next_assessment,
                    f"{model} budget {budget}, fold {fold} development/next held-out fold")
    expected = {
        row["locator"]
        for fold in range(FOLDS)
        for row in loaded[(MODELS[0][0], fold, 0)][1]
    }
    if len(expected) != 1000:
        raise ValueError(f"Expected 1,000 unique Euro-PVI tracks across assessment folds, found {len(expected)}")
    return loaded


def _fold_row(fold: int, result: dict, label_name: str, model: str, budget: int) -> dict:
    return {
        "fold": fold,
        "model": model,
        "budget": budget,
        "label_set": label_name,
        "macro_f1": result["assessment_metrics"]["macro_f1"],
        "error_at_60": result["assessment_at_60"]["error"],
        "coverage_at_60": result["assessment_at_60"]["coverage"],
    }


def evaluate_model_budget(loaded: dict, model: str, budget: int, *, binary: bool,
                          binary_from_logits: bool = False) -> dict:
    name = "binary" if binary else "four_state"
    fold_results = []
    pooled_tracks = []
    for fold in range(FOLDS):
        development, assessment = loaded[(model, fold, budget)]
        result = evaluation.evaluate_fold(development, assessment, binary=binary,
                                          binary_from_logits=binary_from_logits)
        fold_results.append(_fold_row(fold, result, name, model, budget) | {
            "assessment_weight": result["assessment_at_60"]["total_weight"],
            "accepted_weight_at_60": result["assessment_at_60"]["accepted_weight"],
            "incorrect_weight_at_60": result["assessment_at_60"]["incorrect_weight"],
            "development_threshold": result["threshold"],
            "development_reject_all": result["reject_all"],
            "development_coverage": result["development_at_cutoff"]["coverage"],
            "development_error": result["development_at_cutoff"]["error"],
            "assessment_coverage_at_cutoff": result["assessment_at_cutoff"]["coverage"],
            "assessment_error_at_cutoff": result["assessment_at_cutoff"]["error"],
        })
        pooled_tracks.extend(assessment)

    assessment_population = evaluation._task_population(pooled_tracks, binary, binary_from_logits=binary_from_logits)
    fixed_rows = [{
        "total_weight": row["assessment_weight"],
        "accepted_weight": row["accepted_weight_at_60"],
        "incorrect_weight": row["incorrect_weight_at_60"],
    } for row in fold_results]
    pooled_fixed = evaluation.pooled_risk(fixed_rows)
    cutoff_rows = [{
        "total_weight": row["assessment_weight"],
        "accepted_weight": row["assessment_coverage_at_cutoff"] * row["assessment_weight"],
        "incorrect_weight": (row["assessment_error_at_cutoff"] or 0.)
            * row["assessment_coverage_at_cutoff"] * row["assessment_weight"],
    } for row in fold_results]
    pooled_cutoff = evaluation.pooled_risk(cutoff_rows)
    dev_rows = [{
        "total_weight": row["assessment_weight"],
        "accepted_weight": row["development_coverage"] * row["assessment_weight"],
        "incorrect_weight": (row["development_error"] or 0.)
            * row["development_coverage"] * row["assessment_weight"],
    } for row in fold_results]
    pooled_dev = evaluation.pooled_risk(dev_rows)
    errors = [row["error_at_60"] for row in fold_results]
    return {
        "model": model,
        "budget": budget,
        "label_set": name,
        "pooled_oof": {
            "macro_f1": evaluation.classification_metrics(assessment_population)["macro_f1"],
            "error_at_60": pooled_fixed["error"],
            "coverage_at_60": pooled_fixed["coverage"],
            "fold_error_min_max_at_60": [float(min(errors)), float(max(errors))],
            "development_at_5pct": pooled_dev,
            "assessment_at_development_cutoff": pooled_cutoff,
            "folds_meeting_5pct_assessment_error": sum(
                row["assessment_error_at_cutoff"] is not None
                and row["assessment_error_at_cutoff"] <= evaluation.ERROR_TARGET for row in fold_results
            ),
        },
        "fold_mean_sd": {
            "macro_f1": evaluation.mean_sd([row["macro_f1"] for row in fold_results]),
            "error_at_60": evaluation.mean_sd(errors),
            "assessment_coverage_at_development_cutoff": evaluation.mean_sd(
                [row["assessment_coverage_at_cutoff"] for row in fold_results]),
            "assessment_error_at_development_cutoff": evaluation.mean_sd(
                [row["assessment_error_at_cutoff"] for row in fold_results]),
        },
        "folds": fold_results,
    }


def _qwen_error(input_dir: Path) -> dict:
    path = Path(input_dir) / "qwen-report.json"
    data = json.loads(path.read_text())
    metrics = data["metrics"]
    return {
        "four_state": metrics["four_state"]["error_at_60_percent"]["pooled_oof"]["error"],
        "binary": metrics["binary"]["error_at_60_percent"]["pooled_oof"]["error"],
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty CSV")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot(rows: list[dict], qwen_error: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    by_key = {(row["model"], row["budget"], row["label_set"]): row for row in rows}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    x = np.arange(len(BUDGETS))
    for ax, label_set, title in zip(axes, ("four_state", "binary"), ("Four-state", "Binary crossing"), strict=True):
        metric = qwen_error[label_set]
        for model, label, marker, linestyle, color in MODELS:
            values = [by_key[model, budget, label_set] for budget in BUDGETS]
            errors = np.asarray([row["pooled_oof"]["error_at_60"] for row in values]) * 100
            ranges = np.asarray([row["pooled_oof"]["fold_error_min_max_at_60"] for row in values]) * 100
            ax.errorbar(x, errors, yerr=[errors - ranges[:, 0], ranges[:, 1] - errors],
                        fmt="none", ecolor=color, alpha=0.46, elinewidth=0.7, capsize=2, zorder=2)
            ax.plot(x, errors, marker=marker, linestyle=linestyle, color=color,
                    linewidth=1.0, markersize=4, markeredgewidth=0.6, zorder=3)
        qwen = ax.axhline(metric * 100, color="#333a42", linestyle=(0, (7, 3.8)), linewidth=1.55, zorder=1.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(bottom=0, top=max(ax.get_ylim()[1], metric * 116))
        ax.set_xticks(x, BUDGETS, fontsize=9)
        ax.tick_params(axis="y", labelsize=9, length=2)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Error at 60% coverage (%)", fontsize=9)
    fig.supxlabel("Labeled fitting tracks", y=0.02, fontsize=9)
    handles = [Line2D([], [], color=color, marker=marker, linestyle=linestyle,
                      linewidth=1.0, markersize=4, label=label)
               for _, label, marker, linestyle, color in MODELS]
    handles.append(Line2D([], [], color="#333a42", linestyle=(0, (7, 3.8)),
                          linewidth=1.55, label="Qwen3-VL (zero-shot)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=len(handles), frameon=False, fontsize=8,
               handlelength=2.2, columnspacing=0.9)
    fig.subplots_adjust(left=0.10, right=0.995, bottom=0.22, top=0.77, wspace=0.21)
    for extension in ("pdf", "png"):
        fig.savefig(output.with_suffix(f".{extension}"), dpi=240, bbox_inches="tight")
    plt.close(fig)


def replay_budgets(input_dir: Path, output_dir: Path) -> dict:
    """Recompute the paper's budget curves and 0/100-track cutoff table."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Preserving existing replay output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded = _load_all(input_dir)
    results = []
    folds = []
    for model, *_ in MODELS:
        for budget in BUDGETS:
            for binary in (False, True):
                result = evaluate_model_budget(loaded, model, budget, binary=binary)
                results.append(result)
                folds.extend(result["folds"])

    qwen_error = _qwen_error(input_dir)
    cutoff_table = [row for row in results if row["budget"] in (0, 100)]
    report = {
        "status": "complete",
        "protocol": {
            "models": [model for model, *_ in MODELS],
            "budgets": list(BUDGETS),
            "folds": FOLDS,
            "target_coverage": evaluation.TARGET_COVERAGE,
            "cutoff_error_target": evaluation.ERROR_TARGET,
            "tie_rule": "all predictions sharing the threshold are retained",
            "track_weight": "each valid timestep receives weight 1 / number of valid timesteps in its track",
            "binary_rule": "aggregate four-state softmax probabilities; Crossing is class D and Not crossing is A+B+C",
        },
        "qwen_error_at_60": qwen_error,
        "budget_results": results,
        "cutoff_table": cutoff_table,
    }
    output_dir.joinpath("summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    _write_csv(output_dir / "budget-metrics.csv", [
        {"model": row["model"], "budget": row["budget"], "label_set": row["label_set"],
         "macro_f1": row["pooled_oof"]["macro_f1"], "error_at_60": row["pooled_oof"]["error_at_60"],
         "coverage_at_60": row["pooled_oof"]["coverage_at_60"],
         "fold_error_min": row["pooled_oof"]["fold_error_min_max_at_60"][0],
         "fold_error_max": row["pooled_oof"]["fold_error_min_max_at_60"][1]}
        for row in results
    ])
    _write_csv(output_dir / "cutoff-metrics.csv", [
        {"model": row["model"], "budget": row["budget"], "label_set": row["label_set"],
         "macro_f1": row["pooled_oof"]["macro_f1"],
         "development_coverage": row["pooled_oof"]["development_at_5pct"]["coverage"],
         "development_error": row["pooled_oof"]["development_at_5pct"]["error"],
         "assessment_coverage": row["pooled_oof"]["assessment_at_development_cutoff"]["coverage"],
         "assessment_error": row["pooled_oof"]["assessment_at_development_cutoff"]["error"],
         "assessment_folds_meeting_5pct": row["pooled_oof"]["folds_meeting_5pct_assessment_error"]}
        for row in cutoff_table
    ])
    _write_csv(output_dir / "fold-metrics.csv", folds)
    _plot(results, qwen_error, output_dir / "figure-2")
    return report
