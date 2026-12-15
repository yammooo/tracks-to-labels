"""Write shared Euro-PVI inference outputs for the existing CPU head fitter."""

from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from .adaptation import _MODELS, _checksum, _feature_identity, _same_population


_PARTITIONS = {"training": "fit_groups", "development": "validation_groups",
               "assessment": "evaluation_groups"}


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _set_arrays(rows):
    return {
        "offsets": np.cumsum([0, *(len(row["targets"]) for row in rows)], dtype=np.int64),
        "locators": np.asarray([row["locator"] for row in rows], dtype=np.str_),
        "archives": np.asarray([row["archive"] for row in rows], dtype=np.str_),
        "groups": np.asarray([row["group"] for row in rows], dtype=np.str_),
        "targets": np.concatenate([row["targets"] for row in rows]),
        "gt_valid": np.concatenate([row["gt_valid"] for row in rows]),
        "flag__rgb_valid": np.concatenate([row["source_rgb_valid"] for row in rows]),
        "flag__lidar_valid": np.concatenate([row["source_lidar_valid"] for row in rows]),
    }


def save_extraction(output, rows_by_model, checkpoints, fold_plan, complete):
    """Partition the archives by rotation zero; fitting still uses all five rotations."""
    output = Path(output)
    fold_plan = Path(fold_plan)
    fold = json.loads(fold_plan.read_text())["folds"][0]
    reference = sorted(rows_by_model["road-full-e11"], key=lambda row: row["locator"])
    partitions = {split: set(fold[key]) for split, key in _PARTITIONS.items()}
    sizes = {split: sum(row["group"] in groups for row in reference)
             for split, groups in partitions.items()}
    if (not reference or len({row["locator"] for row in reference}) != len(reference)
            or sum(sizes.values()) != len(reference)):
        raise ValueError("Euro-PVI track population does not match the fold plan")
    if complete and (tuple(sizes.values()) != (600, 200, 200)
                     or sum(row["gt_valid"].sum() for row in reference) != 15606):
        raise ValueError("Expected 1,000 tracks and 15,606 labeled slots across the five folds")

    frames = [{"locator": row["locator"], "group": row["group"], "frames": row["frame_indices"],
               **{key: row[key].tolist() for key in ("targets", "gt_valid",
                                                    "source_rgb_valid", "source_lidar_valid")}}
              for row in reference]
    audit = output / "timeline-audit.json"
    _write_json(audit, {"tracks_by_partition": sizes,
                        "scored_timesteps": sum(int(row["gt_valid"].sum()) for row in reference),
                        "timeline_sha256": sha256(json.dumps(frames, sort_keys=True).encode()).hexdigest()})
    manifest = {
        "status": "complete" if complete else "partial",
        "experiment": "E006c-paper-min-ce",
        "audit_sha256": _checksum(audit),
        "subset_plan_sha256": _checksum(fold_plan),
        "partition_fold": fold["evaluation_fold"],
        "models": {},
    }
    for key, spec in _MODELS.items():
        rows = sorted(rows_by_model[key], key=lambda row: row["locator"])
        _same_population(reference, rows, key)
        checkpoint = checkpoints[key]
        entry = {
            "source": spec["source"], "arm": "g-rgb-utonia", "epoch": checkpoint["epoch"],
            "checkpoint_path": os.path.relpath(checkpoint["path"], output),
            "checkpoint_sha256": checkpoint["sha256"],
            "state_sha256": checkpoint["state_sha256"],
            "head": {"weight": "model_state.head.weight", "bias": "model_state.head.bias"},
            "features": {},
        }
        for split, groups in partitions.items():
            records = [row for row in rows if row["group"] in groups]
            if not records:
                continue
            identity = _feature_identity(key, split, entry, manifest)
            path = output / "features" / key / f"{split}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **_set_arrays(records),
                                metadata=np.asarray(json.dumps(identity, sort_keys=True)),
                                features=np.concatenate([row["features"] for row in records]),
                                source_logits=np.concatenate([row["logits"] for row in records]))
            entry["features"][split] = {"path": str(path.relative_to(output)), "sha256": _checksum(path),
                                        "tracks": len(records), "identity": identity}
        manifest["models"][key] = entry
    _write_json(output / "manifest.json", manifest)
