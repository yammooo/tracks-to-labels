"""Fit and score the three source heads on the same saved Euro-PVI draws."""

import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .budgets import BUDGETS, replay_budgets
from .datasets.adaptation import load_folds, load_models
from .evaluation import load_predictions, save_predictions, softmax, verify_population
from .head_fit import fit_head


SOURCES = ("road-full-e11", "loki-full-e8", "joint-plain-e6")
ENSEMBLE = "road-loki-mean"


def fit_directory(output, model, fold, budget):
    return output / "euro-pvi" / model / f"fold-{fold:02d}" / f"budget-{budget:04d}-draw-{fold:02d}"


def save_split_pair(directory, development, assessment):
    save_predictions(directory / "development-predictions.npz", development)
    save_predictions(directory / "assessment-predictions.npz", assessment)


def original_predictions(rows):
    return [{key: value for key, value in row.items() if key not in ("features", "source_logits")}
            | {"logits": row["source_logits"]} for row in rows]


def ensemble_predictions(road, loki):
    verify_population(road, loki, "ROAD–LOKI ensemble")
    by_id = {row["locator"]: row for row in loki}
    tiny = np.finfo(np.float64).tiny
    result = []
    for row in road:
        mean = (softmax(row["logits"]) + softmax(by_id[row["locator"]]["logits"])) / 2
        result.append(row | {"logits": np.log(np.maximum(mean, tiny)).astype(np.float32)})
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run_adaptation(features_manifest: Path, fold_plan: Path, budget_reference: Path,
                   qwen_report: Path | None, output: Path):
    started = time.monotonic()
    torch.set_num_threads(2)
    models = load_models(features_manifest)
    folds = load_folds(fold_plan, budget_reference, models[SOURCES[0]]["rows"])
    output.mkdir(parents=True, exist_ok=False)
    if qwen_report is not None:
        shutil.copyfile(qwen_report, output / "qwen-report.json")
    completed = []
    for name in SOURCES:
        model = models[name]
        rows = {row["locator"]: row for row in model["rows"]}
        for budget in BUDGETS:
            for fold in folds:
                index = fold["fold"]
                directory = fit_directory(output, name, index, budget)
                development = [rows[locator] for locator in fold["development"]]
                assessment = [rows[locator] for locator in fold["assessment"]]
                if budget == 0:
                    save_split_pair(directory, original_predictions(development), original_predictions(assessment))
                    continue
                training = [rows[locator] for locator in fold["fitting"][budget]]
                fitted = fit_head(model["weight"], model["bias"], training, development, assessment)
                save_split_pair(directory, fitted["development"], fitted["assessment"])
                record = {
                    "model": name, "fold": index, "budget": budget,
                    "selected_update": fitted["selected_update"],
                    "actual_optimizer_updates": fitted["actual_optimizer_updates"],
                    "stopping_reason": fitted["stopping_reason"],
                    "source_checkpoint_sha256": model["checkpoint_sha256"],
                }
                torch.save({"model_state": fitted["state_dict"], **record}, directory / "best.pt")
                write_json(directory / "history.json", fitted["history"])
                write_json(directory / "selected-metrics.json", record)
                completed.append(record)
                print(f"{len(completed):02d}/60 fits · {name} fold {index} · {budget} tracks · "
                      f"selected update {record['selected_update']}", flush=True)

    for fold in folds:
        index = fold["fold"]
        for budget in BUDGETS:
            road, loki = [fit_directory(output, name, index, budget) for name in SOURCES[:2]]
            mean_rows = []
            for split in ("development", "assessment"):
                filename = f"{split}-predictions.npz"
                mean_rows.append(ensemble_predictions(load_predictions(road / filename),
                                                      load_predictions(loki / filename)))
            save_split_pair(fit_directory(output, ENSEMBLE, index, budget), *mean_rows)
    if qwen_report is not None:
        replay_budgets(output, output / "replay")
    write_json(output / "fits.json", {"fits_completed": len(completed), "fits": completed,
                                     "seconds": time.monotonic() - started})
    print(f"Completed {len(completed)} head fits in {time.monotonic() - started:.1f} s", flush=True)
