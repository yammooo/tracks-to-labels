"""Source-only training with the paper's fixed splits and equal-track loss."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
from itertools import islice
import json
import math
import os
import random
import time
import tomllib

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset

from .datasets.source import SourceTracks, source_paths
from .evaluation import _task_population, classification_metrics, save_predictions
from .model import build_model, collate_tracks


ARMS = {"track": "g", "track-rgb": "g-rgb", "track-lidar": "g-utonia", "full": "g-rgb-utonia"}
TEMPORAL = {"bilstm": "bilstm-96", "framewise": "framewise-mlp"}


def seed_training(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def equal_track_ce(logits, targets, gt_valid, padding_mask):
    scored = gt_valid & ~padding_mask
    counts = scored.sum(1)
    if (counts == 0).any():
        raise ValueError("A training track has no scored timesteps")
    losses = torch.zeros_like(targets, dtype=logits.dtype)
    losses[scored] = F.cross_entropy(logits[scored], targets[scored], reduction="none")
    return losses.sum(1) / counts


def merged_statistics(statistics):
    """Pool valid training-observation moments from the two sources."""
    counts, means, stds = (torch.tensor([row[key] for row in statistics], dtype=torch.float64)
                           for key in ("count", "mean", "std"))
    count = counts.sum(0)
    mean = (means * counts).sum(0) / count.clamp_min(1)
    variance = sum(c * (s.square() + (m - mean).square()) for c, s, m in zip(counts, stds, means, strict=True))
    std = (variance / count.clamp_min(1)).clamp_min(0).sqrt()
    threshold = statistics[0]["threshold"]
    guarded = [{"column": i, "reason": "entirely-missing" if c == 0 else "near-zero", "std": float(s)}
               for i, (c, s) in enumerate(zip(count, std, strict=True)) if c == 0 or s <= threshold]
    return {"mean": mean.tolist(), "scale": torch.where(std <= threshold, 1., std).tolist(),
            "std": std.tolist(), "count": count.to(torch.int64).tolist(), "threshold": threshold,
            "guarded_columns": guarded}


def logical_batches(sizes, batch_size, seed):
    """Keep the original shuffling generator and joint source queues across epochs."""
    generator = torch.Generator().manual_seed(seed)
    total = sum(sizes)
    queues = [[], []]
    positions = [0, 0]
    while True:
        if len(sizes) == 1:
            order = torch.randperm(total, generator=generator).tolist()
            yield (order[i:i + batch_size] for i in range(0, total, batch_size))
            continue
        # A joint update visits the same number of tracks from each source.
        visits = (total + 1) // 2
        per_source = batch_size // 2
        epoch = []
        for start in range(0, visits, per_source):
            count = min(per_source, visits - start)
            combined = []
            offset = 0
            for source, size in enumerate(sizes):
                taken = 0
                while taken < count:
                    if positions[source] == len(queues[source]):
                        queues[source] = torch.randperm(size, generator=generator).tolist()
                        positions[source] = 0
                    position = positions[source]
                    n = min(count - taken, len(queues[source]) - position)
                    combined.extend(offset + j for j in queues[source][position:position + n])
                    positions[source] += n
                    taken += n
                offset += size
            order = torch.randperm(len(combined), generator=generator).tolist()
            epoch.append([combined[i] for i in order])
        yield iter(epoch)


def physical_batches(dataset, indices, size, executor=None, prefetch=1):
    def collate(group):
        return collate_tracks([dataset[index] for index in group])

    groups = iter(indices[i:i + size] for i in range(0, len(indices), size))
    if executor is None:
        yield from map(collate, groups)
        return
    pending = deque(executor.submit(collate, group) for group in islice(groups, prefetch))
    while pending:
        batch = pending.popleft().result()
        group = next(groups, None)
        if group is not None:
            pending.append(executor.submit(collate, group))
        yield batch


def train_epoch(model, dataset, updates, optimizer, device, recipe, warmup_steps, step, settings, executor):
    model.train()
    total_loss, total_tracks = 0., 0
    for indices in updates:
        step += 1
        lr = recipe["optimizer"]["lr"] * min(step / warmup_steps, 1.)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for batch in physical_batches(dataset, indices, settings["microbatch_tracks"], executor, settings["prefetch"]):
            losses = equal_track_ce(model(batch), *(batch[k].to(device) for k in ("targets", "gt_valid", "padding_mask")))
            (losses.sum() / len(indices)).backward()
            total_loss += float(losses.detach().double().sum())
            total_tracks += len(losses)
        torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["clip_norm"], error_if_nonfinite=True)
        optimizer.step()
    return {"training_ce": total_loss / total_tracks, "training_tracks": total_tracks, "optimizer_step": step, "lr": lr}


@torch.inference_mode()
def validate(model, dataset, settings, executor=None, smoke=False):
    model.eval()
    rows = []
    indices = list(range(len(dataset)))
    size = settings["microbatch_tracks"]
    if smoke:
        indices = indices[:2 * size]
    losses = []
    for batch in physical_batches(dataset, indices, size, executor, settings["prefetch"]):
        predictions = model(batch).float().cpu().numpy()
        for i, length in enumerate(batch["lengths"].tolist()):
            logits = predictions[i, :length].copy()
            targets = batch["targets"][i, :length].numpy()
            valid = batch["gt_valid"][i, :length].numpy()
            selected = logits[valid].astype(np.float64)
            shifted = selected - selected.max(1, keepdims=True)
            ce = np.log(np.exp(shifted).sum(1)) - shifted[np.arange(len(selected)), targets[valid]]
            losses.append(ce.mean())
            metadata = batch["prediction_metadata"][i]
            rows.append({"locator": batch["locators"][i], "group": metadata["group"],
                         "logits": logits, "targets": targets, "gt_valid": valid,
                         **{f"source_{key}": np.asarray(value) for key, value in metadata.get("source_flags", {}).items()}})
    four = classification_metrics(_task_population(rows))["macro_f1"]
    binary = classification_metrics(_task_population(rows, binary=True))["macro_f1"]
    return {"ce": float(np.mean(losses)), "macro_f1": four, "binary_macro_f1": binary, "tracks": len(rows)}, rows


def save_checkpoint(path, model, evidence):
    temporary = path.with_suffix(".tmp")
    torch.save({"model_state": model.state_dict(), **evidence}, temporary)
    temporary.replace(path)


def train(args):
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    recipe = config["training"].copy()
    if args.seed is not None:
        recipe["seed"] = args.seed
    if args.epochs is not None:
        recipe["epochs"] = args.epochs
    if recipe["epochs"] <= 0 or recipe["batch_tracks"] <= 0:
        raise ValueError("Expected positive epochs and batch size")
    if not args.custom and recipe["batch_tracks"] != 64:
        raise ValueError("Paper runs use 64-track updates. Pass --custom to change the batch size")
    arm, temporal = ARMS[args.inputs], TEMPORAL[args.temporal]
    if not args.custom and (args.source == "joint" or args.temporal == "framewise") and args.inputs != "full":
        raise ValueError("The paper uses all inputs for joint training and for the framewise comparison")
    if not args.custom and args.source == "joint" and args.temporal == "framewise":
        raise ValueError("The paper's framewise comparison is single-source")
    if args.source == "joint" and recipe["batch_tracks"] % 2:
        raise ValueError("Joint updates require an even batch size to balance both sources")
    settings = config[args.source].copy()
    if "utonia" not in arm:
        settings["microbatch_tracks"] = settings.get("microbatch_tracks_without_lidar", settings["microbatch_tracks"])
        settings["prefetch"] = 0
    sources = ("road-waymo", "loki") if args.source == "joint" else (args.source,)
    device = torch.device(args.device)
    torch.set_num_threads(2)
    seed_training(recipe["seed"])
    cap_allocator = settings.get("cap_rtx4080_allocator", settings.get("aalto_allocator_cap", False))
    if device.type == "cuda" and cap_allocator and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 4080 Laptop GPU":
        free, total = torch.cuda.mem_get_info()
        cap = min(int(.89 * total), free - 768 * 1024**2)
        if cap < 11_000_000_000:
            raise RuntimeError("The Aalto profile needs the idle GPU")
        torch.cuda.set_per_process_memory_fraction(cap / total)
    started = time.monotonic()
    with ExitStack() as stack:
        datasets = {}
        for name in sources:
            paths = source_paths(args.paths, name)
            for split in ("training", "validation"):
                dataset = SourceTracks(*paths, split, arm, allow_bounded=args.smoke)
                stack.callback(dataset.close)
                if dataset.dataset != name:
                    raise ValueError(f"Expected {name} cache and prepared tracks")
                datasets[name, split] = dataset
        parts = [datasets[name, "training"] for name in sources]
        normalization = parts[0].normalization
        if len(parts) == 2:
            normalization = {key: merged_statistics([part.normalization[key] for part in parts])
                             for key in ("baseline", "bbox")}
            for dataset in datasets.values():
                dataset.normalization = normalization
        executor = stack.enter_context(ThreadPoolExecutor(settings["prefetch"])) if settings["prefetch"] else None
        training_data = parts[0] if len(parts) == 1 else ConcatDataset(parts)
        sizes = [len(part) for part in parts]
        steps_per_epoch = math.ceil(sum(sizes) / recipe["batch_tracks"])
        warmup = recipe["warmup_epochs"] * steps_per_epoch
        schedule = logical_batches(sizes, recipe["batch_tracks"], recipe["seed"])
        model = build_model(settings["profile"], arm=arm, temporal=temporal).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), **recipe["optimizer"])
        args.output.mkdir(parents=True, exist_ok=False)
        provenance = {}
        for name in sources:
            cache, collection, setup, bbox = source_paths(args.paths, name)
            manifests = {"cache": cache / "manifest.json", "collection": collection / "manifest.json",
                         "setup": setup, "bbox": bbox / "manifest.json"}
            provenance[name] = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in manifests.items()}
        run = {"source": args.source, "arm": arm, "temporal": temporal, "normalization": normalization,
               "training_config": recipe, "execution": settings, "warmup_updates": warmup,
               "paper_recipe": not args.custom,
               "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
               "input_sha256": provenance,
               "populations": {source: {split: len(datasets[source, split]) for split in ("training", "validation")}
                               for source in sources}, "smoke": args.smoke}
        (args.output / "config.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
        history = []
        best_f1, f1_checkpoint_ce, best_ce = -math.inf, math.inf, math.inf
        stale, step = 0, 0
        for epoch in range(1, (1 if args.smoke else recipe["epochs"]) + 1):
            updates = next(schedule)
            if args.smoke:
                updates = islice(updates, 1)
            trained = train_epoch(model, training_data, updates, optimizer, device, recipe, warmup, step, settings, executor)
            step = trained["optimizer_step"]
            metrics, predictions = {}, {}
            for name in sources:
                metrics[name], predictions[name] = validate(model, datasets[name, "validation"], settings, executor, args.smoke)
            ce = float(np.mean([m["ce"] for m in metrics.values()]))
            f1 = float(np.mean([m["macro_f1"] for m in metrics.values()]))
            stale = 0 if f1 > best_f1 else stale + 1
            selection = {"epoch": epoch, "ce": ce, "f1": f1}
            evidence = run | {"epoch": epoch, "selection": selection, "validation": metrics}
            if f1 > best_f1 or (f1 == best_f1 and ce < f1_checkpoint_ce):
                best_f1, f1_checkpoint_ce = f1, ce
                save_checkpoint(args.output / "best.pt", model, evidence)
            if ce < best_ce:
                best_ce = ce
                save_checkpoint(args.output / "best-ce.pt", model, evidence)
                for name, rows in predictions.items():
                    save_predictions(args.output / "best-ce-validation" / f"{name}.npz", rows)
            save_checkpoint(args.output / "last.pt", model, evidence)
            row = {"epoch": epoch, **trained, "validation_ce": ce, "validation_f1": f1, "validation": metrics}
            history.append(row)
            (args.output / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
            print(f"Epoch {epoch} · {step} updates · val CE {ce:.6f} · val F1 {f1:.6f}", flush=True)
            if stale >= recipe["patience"]:
                break
        (args.output / "status.json").write_text(json.dumps({"status": "complete", "smoke": args.smoke,
            "epochs": len(history), "optimizer_steps": step, "seconds": time.monotonic() - started,
            "selected_epoch": min(history, key=lambda row: row["validation_ce"])["epoch"]}, indent=2) + "\n")
