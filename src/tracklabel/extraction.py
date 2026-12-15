"""Extract paper-model features and logits from native Euro-PVI sequences."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import tomllib

import numpy as np

from .datasets.adaptation import _MODELS, _checksum, _state_sha256
from .inference import encode_sequence, fold_groups, resolve_paths


MODEL_KEYS = tuple(_MODELS)


def _read_config(path: Path) -> dict:
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    checkpoints = config.get("checkpoints")
    if not isinstance(checkpoints, dict) or set(checkpoints) != set(MODEL_KEYS):
        raise ValueError(f"Expected checkpoint entries for {', '.join(MODEL_KEYS)}")
    for key in MODEL_KEYS:
        entry = checkpoints[key]
        if (not isinstance(entry, dict) or not isinstance(entry.get("path_key"), str)
                or not entry["path_key"] or type(entry.get("epoch")) is not int
                or entry["epoch"] != _MODELS[key]["epoch"]
                or not isinstance(entry.get("sha256"), str) or len(entry["sha256"]) != 64):
            raise ValueError(f"Invalid checkpoint identity for {key}")
        profile = entry.get("profile")
        if profile is not None and not isinstance(profile, dict):
            raise ValueError(f"Checkpoint profile must be a table for {key}")
    for section in ("evaluation", "inference", "profile"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing [{section}] settings")
    return config


def _load_checkpoints(config: dict, paths: dict, device: str) -> tuple[dict, dict]:
    import torch

    from .model import build_model

    checkpoints, models, records = config["checkpoints"], {}, {}
    for key in MODEL_KEYS:
        entry = checkpoints[key]
        checkpoint_path = paths[entry["path_key"]]
        digest = _checksum(checkpoint_path)
        if digest != entry["sha256"]:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {key}: {checkpoint_path}")
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if saved.get("epoch") != entry["epoch"]:
            raise ValueError(f"Checkpoint epoch mismatch for {key}")
        state = saved.get("model_state")
        if not isinstance(state, dict):
            raise ValueError(f"Checkpoint has no model state for {key}")
        profile = entry.get("profile", config["profile"])
        model = build_model(profile).to(device).eval()
        model.load_state_dict(state, strict=True)
        model.requires_grad_(False)
        models[key] = {"model": model, "normalization": saved["normalization"]}
        records[key] = {"path": checkpoint_path, "epoch": entry["epoch"],
                        "sha256": digest, "state_sha256": _state_sha256(state)}
        del saved
    return models, records


def _track_row(sample: dict, prediction, features, group: str, sequence: str,
               euro_pvi_root: Path) -> dict:
    metadata = sample["prediction_metadata"]
    frame_indices = list(metadata["frame_indices"])
    length = len(frame_indices)
    archive_path = Path(sample["archive"]).resolve()
    try:
        archive = archive_path.relative_to(euro_pvi_root).as_posix()
    except ValueError as error:
        raise ValueError(f"Euro-PVI annotation archive is outside the dataset root: {archive_path}") from error
    return {
        "locator": sample["locator"], "group": group, "sequence": sequence,
        "frame_indices": frame_indices,
        "logits": prediction[:length].detach().cpu().numpy().astype(np.float32, copy=True),
        "features": features[:length].detach().cpu().numpy().astype(np.float32, copy=True),
        "targets": sample["targets"].numpy().astype(np.int64, copy=True),
        "gt_valid": sample["gt_valid"].numpy().astype(bool, copy=True),
        "archive": archive,
        **{f"source_{key}": np.asarray(value).copy()
           for key, value in metadata["source_flags"].items()},
    }


def extract_euro_pvi(paths_file: str | Path, config_file: str | Path,
                     output: str | Path, selected=None, *, fit_heads=False) -> dict:
    """Run each checkpoint on the same encoded sequences and save adaptation inputs.

    ``selected`` limits a smoke extraction. The output directory must be new.
    """
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    from .datasets.adaptation_export import save_extraction
    from .datasets.euro_pvi import EuroPVIAdapter, sample_for
    from .encoders import ImageEncoder, TinyUtoniaEncoder
    from .model import collate_tracks

    config_path, paths_path = Path(config_file), Path(paths_file)
    config = _read_config(config_path)
    path_keys = tuple(config["checkpoints"][key]["path_key"] for key in MODEL_KEYS)
    if len(set(path_keys)) != len(path_keys):
        raise ValueError("Each checkpoint must use a distinct paths.toml key")
    paths = resolve_paths(paths_path, checkpoint_keys=path_keys)
    if fit_heads and (selected is not None or "euro_pvi_protocol" not in paths):
        raise ValueError("--fit-heads requires a full extraction and euro_pvi_protocol in paths.toml")
    fold_digest = _checksum(paths["fold_plan"])
    if fold_digest != config["evaluation"].get("fold_plan_sha256"):
        raise ValueError("Expected the configured Euro-PVI fold-plan checksum")
    _, by_sequence = fold_groups(paths["fold_plan"])
    adapter = EuroPVIAdapter(paths["euro_pvi"], paths.get("euro_pvi_protocol"))
    if set(adapter.sequences()) != set(by_sequence):
        raise ValueError("Euro-PVI sequence IDs do not match the saved fold plan")
    sequences = sorted(selected) if selected is not None else sorted(by_sequence)
    if len(set(sequences)) != len(sequences) or set(sequences) - set(by_sequence):
        raise ValueError("Smoke sequences must be distinct IDs from the saved fold plan")
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen Tiny-Utonia encoder requires a CUDA environment")

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(2)
    seed = config["inference"].get("seed", 0)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    models, checkpoint_records = _load_checkpoints(config, paths, "cuda")
    dino = ImageEncoder(paths["dino_code"], paths["dino_weights"], "cuda")
    tiny = TinyUtoniaEncoder(paths["utonia_code"], paths["tiny_weights"], "cuda")
    batch_size = config["inference"].get("batch_tracks", 2)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("inference.batch_tracks must be a positive integer")
    rows_by_model = {key: [] for key in MODEL_KEYS}
    for index, sequence_id in enumerate(sequences, 1):
        records = encode_sequence(adapter, sequence_id, dino, tiny, seed)
        for key in MODEL_KEYS:
            state = models[key]
            samples = [sample_for(record, state["normalization"]) for record in records]
            for start in range(0, len(samples), batch_size):
                batch = samples[start:start + batch_size]
                with torch.inference_mode():
                    logits, features = state["model"](collate_tracks(batch), return_features=True)
                for sample, prediction, representation in zip(
                        batch, logits, features, strict=True):
                    rows_by_model[key].append(_track_row(
                        sample, prediction, representation, by_sequence[sequence_id], sequence_id,
                        adapter.root))
        if index == 1 or index % 20 == 0 or index == len(sequences):
            print(f"Encoded {index}/{len(sequences)} sequences, "
                  f"{len(rows_by_model[MODEL_KEYS[0]])} tracks per model", flush=True)

    complete = selected is None
    if complete:
        for key, rows in rows_by_model.items():
            labels = sum(int(row["gt_valid"].sum()) for row in rows)
            if (len(rows), labels) != (1000, 15606):
                raise ValueError(f"Unexpected full Euro-PVI size for {key}: {len(rows)} tracks, {labels} labels")
    save_extraction(output, rows_by_model, checkpoint_records, paths["fold_plan"], complete)
    summary = {"status": "complete" if complete else "partial", "fold_plan_sha256": fold_digest,
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
               "tracks_per_model": len(rows_by_model[MODEL_KEYS[0]]), "sequences": len(sequences),
               "tiny_sweeps": tiny.calls, "seconds": time.perf_counter() - started}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if fit_heads:
        from .adaptation import run_adaptation

        run_adaptation(output / "manifest.json", paths["fold_plan"],
                       paths["euro_pvi_protocol"] / "protocol", output / "head-fits")
    return summary
