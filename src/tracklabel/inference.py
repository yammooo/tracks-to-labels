"""Stream Euro-PVI sequences through the frozen encoders and ROAD checkpoint."""

import hashlib
import json
import os
from pathlib import Path
import random
import time
import tomllib

import numpy as np

from .budgets import evaluate_model_budget


MODEL = "road-full-e11"


def resolve_paths(path):
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    keys = ("euro_pvi", "fold_plan", "road_checkpoint", "dino_code", "dino_weights", "utonia_code", "tiny_weights")
    inputs = {key: (path.parent / Path(settings[key]).expanduser()).resolve() for key in keys}
    for key, value in inputs.items():
        if not value.exists():
            raise FileNotFoundError(f"{key}: {value}")
    return inputs


def fold_groups(path):
    folds = json.loads(path.read_text())["folds"]
    if [row["evaluation_fold"] for row in folds] != list(range(5)):
        raise ValueError("Expected five ordered Euro-PVI evaluation folds")
    by_sequence = {}
    for fold in folds:
        for group in fold["evaluation_groups"]:
            for sequence in json.loads(group):
                if sequence in by_sequence:
                    raise ValueError(f"Sequence appears twice in the fold plan: {sequence}")
                by_sequence[sequence] = group
    return folds, by_sequence


def save_predictions(path, tracks):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("logits", "targets", "gt_valid", "source_rgb_valid", "source_lidar_valid")
    arrays = {field: np.concatenate([track[field] for track in tracks]) for field in fields}
    offsets = np.cumsum([0] + [len(track["targets"]) for track in tracks])
    metadata = [{key: value for key, value in track.items() if key not in fields} for track in tracks]
    np.savez_compressed(path, offsets=offsets, metadata=np.array(json.dumps(metadata)), **arrays)


def save_fold_results(output, rows, folds):
    evaluated = {}
    for descriptor in folds:
        fold = descriptor["evaluation_fold"]
        validation = set(descriptor["validation_groups"])
        held_out = set(descriptor["evaluation_groups"])
        development = [row for row in rows if row["group"] in validation]
        assessment = [row for row in rows if row["group"] in held_out]
        if validation & held_out or len(development) != 200 or len(assessment) != 200:
            raise ValueError(f"Unexpected Euro-PVI populations in rotation {fold}")
        folder = output / "euro-pvi" / MODEL / f"fold-{fold:02d}" / f"budget-0000-draw-{fold:02d}"
        save_predictions(folder / "development-predictions.npz", development)
        save_predictions(folder / "assessment-predictions.npz", assessment)
        evaluated[MODEL, fold, 0] = (development, assessment)
    return {name: evaluate_model_budget(evaluated, MODEL, 0, binary=binary)
            for name, binary in (("four_state", False), ("binary", True))}


def encode_sequence(adapter, sequence_id, dino, tiny, seed):
    import torch

    # Match the original spatial extraction, including the seed and sparse-kernel flags.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    try:
        with torch.inference_mode():
            return adapter.encode_sequence(adapter.load_sequence(sequence_id), dino, tiny, "cuda")
    finally:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True


def predict_road(paths_file, config_file, output, selected=None):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    from .datasets.euro_pvi import EuroPVIAdapter, sample_for
    from .encoders import ImageEncoder, TinyUtoniaEncoder
    from .model import build_model, collate_tracks

    paths = resolve_paths(paths_file)
    with config_file.open("rb") as stream:
        config = tomllib.load(stream)
    checkpoint_path = paths["road_checkpoint"]
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if digest != config["checkpoint"]["sha256"]:
        raise ValueError("Expected the configured ROAD checkpoint checksum")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != config["checkpoint"]["epoch"]:
        raise ValueError("Checkpoint epoch does not match the experiment config")
    fold_digest = hashlib.sha256(paths["fold_plan"].read_bytes()).hexdigest()
    if fold_digest != config["evaluation"]["fold_plan_sha256"]:
        raise ValueError("Expected the configured Euro-PVI fold-plan checksum")
    folds, by_sequence = fold_groups(paths["fold_plan"])
    adapter = EuroPVIAdapter(paths["euro_pvi"])
    if set(adapter.sequences()) != set(by_sequence):
        raise ValueError("Euro-PVI sequence IDs do not match the saved fold plan")
    sequences = sorted(selected) if selected else sorted(by_sequence)
    if len(set(sequences)) != len(sequences) or set(sequences) - set(by_sequence):
        raise ValueError("Smoke sequences must be distinct sequence IDs from the fold plan")
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen Tiny-Utonia encoder requires a CUDA environment")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(2)
    seed = config["inference"]["seed"]
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = build_model(config["profile"]).to("cuda").eval()
    model.load_state_dict(checkpoint["model_state"], strict=True)
    dino = ImageEncoder(paths["dino_code"], paths["dino_weights"], "cuda")
    tiny = TinyUtoniaEncoder(paths["utonia_code"], paths["tiny_weights"], "cuda")
    batch_size = config["inference"]["batch_tracks"]
    rows = []
    for index, sequence_id in enumerate(sequences, 1):
        records = encode_sequence(adapter, sequence_id, dino, tiny, seed)
        samples = [sample_for(record, checkpoint["normalization"]) for record in records]
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            with torch.inference_mode():
                logits = model(collate_tracks(batch)).cpu().numpy()
            for sample, prediction in zip(batch, logits, strict=True):
                metadata = sample["prediction_metadata"]
                frames = metadata["frame_indices"]
                rows.append({
                    "locator": sample["locator"], "group": by_sequence[sequence_id],
                    "sequence": sequence_id, "frame_indices": list(frames),
                    "logits": prediction[:len(frames)].copy(),
                    "targets": sample["targets"].numpy(), "gt_valid": sample["gt_valid"].numpy(),
                    **{f"source_{key}": np.asarray(value) for key, value in metadata["source_flags"].items()},
                })
        if index == 1 or index % 20 == 0 or index == len(sequences):
            print(f"Encoded {index}/{len(sequences)} sequences, {len(rows)} tracks", flush=True)

    labels = sum(int(row["gt_valid"].sum()) for row in rows)
    if not selected and (len(rows), labels) != (1000, 15606):
        raise ValueError(f"Unexpected full Euro-PVI benchmark size: {len(rows)} tracks, {labels} labeled slots")
    save_predictions(output / "predictions.npz", rows)
    summary = {"checkpoint_sha256": digest, "fold_plan_sha256": fold_digest,
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
               "tracks": len(rows), "scored_timesteps": labels, "sequences": len(sequences),
               "seconds": time.perf_counter() - started}
    if not selected:
        summary["metrics"] = save_fold_results(output, rows, folds)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
