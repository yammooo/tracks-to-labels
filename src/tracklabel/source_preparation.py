"""Native ROAD/LOKI preparation helpers for the companion repository."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from .encoders import (DINO_PTH_SHA256, DINO_REVISION, TINY_SHA256, UTONIA_REVISION,
                       _verify_code)


INPUT_CONFIG_KIND = "tracks-to-labels-native-source-inputs"
MIN_FREE_GB = 20.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_encoder_assets(dino_code: Path, dino_weights: Path,
                            utonia_code: Path, tiny_weights: Path) -> dict:
    """Verify the two frozen assets against identities used by inference."""
    dino_code = _verify_code(dino_code, DINO_REVISION)
    utonia_code = _verify_code(utonia_code, UTONIA_REVISION)
    dino_weights, tiny_weights = Path(dino_weights).resolve(), Path(tiny_weights).resolve()
    if not dino_weights.is_file() or sha256(dino_weights) != DINO_PTH_SHA256:
        raise ValueError(f"Expected pinned DINOv3 ViT-B/16 checkpoint: {dino_weights}")
    if not tiny_weights.is_file() or sha256(tiny_weights) != TINY_SHA256:
        raise ValueError(f"Expected pinned Tiny-Utonia checkpoint: {tiny_weights}")
    return {
        "dino_code": {"path": str(dino_code), "revision": DINO_REVISION},
        "dino_weights": {"path": str(dino_weights), "sha256": DINO_PTH_SHA256},
        "utonia_code": {"path": str(utonia_code), "revision": UTONIA_REVISION},
        "tiny_weights": {"path": str(tiny_weights), "sha256": TINY_SHA256},
    }


def write_native_input_config(workspace: Path, source: str, source_paths: dict[str, Path],
                              assets: dict, transform_path: Path) -> Path:
    config_dir = Path(workspace).resolve() / f"native-config/{source}"
    config_dir.mkdir(parents=True, exist_ok=True)
    transform_path = Path(transform_path).resolve()
    transform_target = config_dir / "loki-transform.json"
    transform_bytes = transform_path.read_bytes()
    if transform_target.exists() and transform_target.read_bytes() != transform_bytes:
        raise FileExistsError(f"Existing native config uses a different LOKI transform: {transform_target}")
    if not transform_target.exists():
        transform_target.write_bytes(transform_bytes)
    config = {key: str(Path(value).resolve()) for key, value in source_paths.items() if value is not None}
    config.update(dino_code=assets["dino_code"]["path"], dino_weights=assets["dino_weights"]["path"])
    record = {
        "schema_version": 1,
        "kind": INPUT_CONFIG_KIND,
        "status": "complete",
        "config": config,
        "assets": assets,
        "transform_sha256": sha256(transform_target),
    }
    probe_path = config_dir / "probe.json"
    encoded = json.dumps(record, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    if probe_path.exists() and probe_path.read_bytes() != encoded:
        raise FileExistsError(f"Existing native inputs differ: {probe_path}")
    if not probe_path.exists():
        temporary = probe_path.with_suffix(".json.tmp")
        temporary.write_bytes(encoded)
        temporary.replace(probe_path)
    return config_dir


def run_spatial_from_environment() -> None:
    """Run the standalone companion cache builder in the selected GPU Python."""
    import os
    args = json.loads(os.environ["TRACKLABEL_SPATIAL_ARGS"])
    probe = Path(args["probe"])
    record = json.loads((probe / "probe.json").read_text())
    if record.get("kind") != INPUT_CONFIG_KIND or record.get("status") != "complete":
        raise ValueError("Invalid native source-input record")
    if sha256(probe / "loki-transform.json") != record["transform_sha256"]:
        raise ValueError("LOKI transform changed after native-input configuration")
    config = record["config"]
    if args["source"] == "loki":
        from .native_source import spatial_cache
        run_args = SimpleNamespace(
            outputs_root=Path(args["workspace"]),
            probe=probe,
            loki_root=Path(config["loki_root"]) if config.get("loki_root") else None,
            utonia_code=Path(args["utonia_code"]),
            tiny_checkpoint=Path(args["tiny_weights"]),
            device=args["device"],
            scope=args["scope"],
            groups=Path(args["groups"]) if args.get("groups") else None,
            estimate=Path(args["estimate"]) if args.get("estimate") else None,
            min_free_gb=MIN_FREE_GB,
            output=Path(args["output"]),
        )
        spatial_cache.run(run_args)
        return
    if args["source"] == "road-waymo":
        from .native_source.road_cache import run_road_cache
        run_road_cache(args, config, probe)
        return
    raise ValueError(f"Unknown source: {args['source']}")
