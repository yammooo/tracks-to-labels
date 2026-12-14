"""CPU linear-head fitting used by the paper's Euro-PVI adaptation replay."""

from __future__ import annotations

import copy

import numpy as np


MAX_UPDATES = 10_000
CHECK_UPDATES = (1, 5, 10, 25, 50, 100, *range(200, 10_001, 100))
PATIENCE_UPDATES = 1_500
BATCH_SIZE = 64
FIT_SEED = 0
OPTIMIZER = {"lr": 3e-4, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8}
CLIP_NORM = 1.0


def _torch():
    """Import training-only dependencies lazily so replay imports stay CPU-light."""
    try:
        import torch
    except ModuleNotFoundError as error:
        raise RuntimeError("Head fitting requires the optional PyTorch dependency") from error
    return torch


def _validate_rows(rows, name):
    if not rows:
        raise ValueError(f"{name} population is empty")
    seen = set()
    for row in rows:
        features = np.asarray(row["features"])
        source_logits = np.asarray(row["source_logits"])
        targets = np.asarray(row["targets"])
        valid = np.asarray(row["gt_valid"], dtype=bool)
        length = len(targets)
        if (features.shape != (length, 128) or source_logits.shape != (length, 4)
                or valid.shape != (length,) or length == 0 or not valid.any()):
            raise ValueError(f"Invalid track arrays in {name}: {row.get('locator')}")
        if (features.dtype != np.float32 or targets.dtype != np.int64
                or not np.isfinite(features).all() or not np.isfinite(source_logits).all()):
            raise ValueError(f"Expected finite float32 features/logits and int64 targets in {name}")
        if ((targets[valid] < 0) | (targets[valid] >= 4)).any():
            raise ValueError(f"Invalid four-state label in {name}: {row.get('locator')}")
        locator, group = row.get("locator"), row.get("group")
        if not isinstance(locator, str) or not locator or locator in seen:
            raise ValueError(f"Tracks in {name} need unique nonempty locators")
        if not isinstance(group, str) or not group:
            raise ValueError(f"Tracks in {name} need a nonempty group")
        seen.add(locator)


def _prediction_metrics(rows):
    """Match legacy prediction_metrics: mean per-track CE and track-weighted F1."""
    confusion = np.zeros((4, 4), dtype=np.float64)
    track_losses = []
    for row in rows:
        logits = np.asarray(row["logits"], dtype=np.float64)
        targets = np.asarray(row["targets"], dtype=np.int64)
        valid = np.asarray(row["gt_valid"], dtype=bool)
        selected = logits[valid]
        labels = targets[valid]
        shifted = selected - selected.max(axis=1, keepdims=True)
        losses = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(labels)), labels]
        track_losses.append(float(losses.mean()))
        predictions = selected.argmax(axis=1)
        np.add.at(confusion, (labels, predictions), 1.0 / len(labels))
    support, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    denominator = support + predicted
    f1 = np.divide(2 * confusion.diagonal(), denominator,
                   out=np.zeros(4, dtype=np.float64), where=denominator != 0)
    return {"track_ce": float(np.mean(track_losses)), "macro_f1": float(f1.mean())}


def _prediction_rows(model, rows, loader):
    torch = _torch()
    result = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            inputs = batch["features"]
            lengths = batch["lengths"]
            logits = model(inputs, lengths)
            for index, length in enumerate(lengths.tolist()):
                source = rows[batch["indices"][index]]
                prediction = {key: value for key, value in source.items()
                              if key not in ("features", "source_logits")}
                prediction["logits"] = logits[index, :length].cpu().numpy().astype(np.float32, copy=True)
                prediction["targets"] = np.asarray(source["targets"], dtype=np.int64).copy()
                prediction["gt_valid"] = np.asarray(source["gt_valid"], dtype=bool).copy()
                result.append(prediction)
    return result


def fit_head(weight, bias, fit_rows, development, assessment) -> dict:
    """Fit a frozen-feature 128→4 head and evaluate its minimum-CE checkpoint.

    The update-zero checkpoint is eligible. Training follows the historical
    E006c CPU protocol: shuffled batches of 64 from one persistent DataLoader,
    equal per-track CE, AdamW, global gradient clipping, the sparse original
    validation schedule, and strict 1,500-update CE patience.
    """
    torch = _torch()
    from torch import nn
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.data import DataLoader, Dataset

    from .training import equal_track_ce, seed_training

    fit_rows, development, assessment = list(fit_rows), list(development), list(assessment)
    _validate_rows(fit_rows, "fit")
    _validate_rows(development, "development")
    _validate_rows(assessment, "assessment")
    if not isinstance(weight, torch.Tensor) or not isinstance(bias, torch.Tensor):
        raise TypeError("weight and bias must be CPU PyTorch tensors")
    if weight.device.type != "cpu" or bias.device.type != "cpu":
        raise ValueError("weight and bias must be on CPU")
    if tuple(weight.shape) != (4, 128) or tuple(bias.shape) != (4,):
        raise ValueError("Expected the frozen source head dimensions 128→4")
    if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
        raise ValueError("Source head contains nonfinite parameters")

    seed_training(FIT_SEED)

    class TrackRows(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            return {"index": index,
                    "features": torch.from_numpy(np.asarray(row["features"], dtype=np.float32)),
                    "targets": torch.from_numpy(np.asarray(row["targets"], dtype=np.int64)),
                    "gt_valid": torch.from_numpy(np.asarray(row["gt_valid"], dtype=bool))}

    def collate(samples):
        lengths = torch.tensor([len(row["targets"]) for row in samples], dtype=torch.int64)
        targets = pad_sequence([row["targets"] for row in samples], batch_first=True, padding_value=-100)
        gt_valid = pad_sequence([row["gt_valid"] for row in samples], batch_first=True, padding_value=False)
        return {"indices": [row["index"] for row in samples],
                "features": pad_sequence([row["features"] for row in samples], batch_first=True, padding_value=0.),
                "targets": targets, "gt_valid": gt_valid, "lengths": lengths,
                "padding_mask": torch.arange(int(lengths.max()))[None, :] >= lengths[:, None]}

    def loader(rows, *, training):
        return DataLoader(TrackRows(rows), batch_size=BATCH_SIZE, shuffle=training, drop_last=False,
                          generator=torch.Generator().manual_seed(FIT_SEED), collate_fn=collate)

    class AdaptationHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(128, 4)

        def forward(self, inputs, lengths):
            logits = self.linear(inputs)
            valid = torch.arange(inputs.shape[1])[None, :] < lengths[:, None]
            return logits.masked_fill(~valid[..., None], 0.)

    model = AdaptationHead().cpu()
    with torch.no_grad():
        model.linear.weight.copy_(weight.to(dtype=torch.float32))
        model.linear.bias.copy_(bias.to(dtype=torch.float32))
    training_loader = loader(fit_rows, training=True)
    development_loader = loader(development, training=False)
    optimizer = torch.optim.AdamW(model.parameters(), **OPTIMIZER)
    iterator = None

    def next_batch():
        nonlocal iterator
        if iterator is None:
            iterator = iter(training_loader)
        try:
            return next(iterator)
        except StopIteration:
            iterator = iter(training_loader)
            try:
                return next(iterator)
            except StopIteration as error:
                raise ValueError("Fit population produced no batches") from error

    schedule = tuple(step for step in CHECK_UPDATES if step <= MAX_UPDATES)
    if not schedule or schedule[-1] != MAX_UPDATES:
        raise ValueError("Update schedule must include MAX_UPDATES")
    history, best_state = [], None
    best_ce, selected_update, last_improvement = None, None, 0

    def check(update):
        nonlocal best_ce, selected_update, last_improvement, best_state
        predictions = _prediction_rows(model, development, development_loader)
        metrics = _prediction_metrics(predictions)
        ce = metrics["track_ce"]
        selected = best_ce is None or ce < best_ce
        if selected:
            best_ce, selected_update, last_improvement = ce, update, update
            best_state = copy.deepcopy(model.state_dict())
        history.append({"optimizer_step": update, "validation_ce": ce,
                        "validation_f1": metrics["macro_f1"], "selected": selected})

    check(0)
    completed_updates = 0
    stopping_reason = "update_cap"
    for update in schedule:
        for _ in range(update - completed_updates):
            batch = next_batch()
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["features"], batch["lengths"])
            losses = equal_track_ce(logits, batch["targets"], batch["gt_valid"], batch["padding_mask"])
            losses.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
            optimizer.step()
        completed_updates = update
        check(update)
        if update - last_improvement >= PATIENCE_UPDATES:
            stopping_reason = "patience"
            break

    model.load_state_dict(best_state, strict=True)
    state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    development_predictions = _prediction_rows(model, development, development_loader)
    assessment_predictions = _prediction_rows(model, assessment, loader(assessment, training=False))
    return {"state_dict": state_dict, "history": history, "selected_update": selected_update,
            "actual_optimizer_updates": completed_updates, "stopping_reason": stopping_reason,
            "development": development_predictions, "assessment": assessment_predictions}
