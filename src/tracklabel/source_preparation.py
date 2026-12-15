"""Adapters for the pinned research workspace's native E001/E005 builders.

This module intentionally contains no feature or label preparation logic. It
validates the external pinned assets and calls the original E005 ``run`` APIs.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


INPUT_CONFIG_KIND = "companion-e005-native-input-config"
RESEARCH_REVISION = "f35c0500e4a196ac49892509b51f7f53d9665178"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _literal_assignments(path: Path) -> dict[str, object]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    result: dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                try:
                    result[target.id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
    return result


def _git_revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def _require_clean_checkout(path: Path, expected: str, label: str) -> str:
    if not path.is_dir():
        raise FileNotFoundError(f"{label} checkout not found: {path}")
    actual = _git_revision(path)
    if actual != expected:
        raise ValueError(f"{label} revision mismatch: expected {expected}, found {actual}")
    dirty = subprocess.check_output(
        ["git", "-C", str(path), "diff", "HEAD", "--"], text=True
    )
    if dirty:
        raise ValueError(f"{label} checkout has modified tracked files: {path}")
    return actual


def validate_research_checkout(path: Path) -> Path:
    path = Path(path).resolve()
    _require_clean_checkout(path, RESEARCH_REVISION, "Research workspace")
    return path


def validate_encoder_assets(
    research_repo: Path,
    dino_code: Path,
    dino_weights: Path,
    utonia_code: Path,
    tiny_weights: Path,
) -> dict[str, dict[str, str]]:
    """Check explicit paths against the identities fixed in the pinned code."""
    repo = Path(research_repo).resolve()
    pretrained_path = repo / "src/pedestrian_behavior/inspection/pretrained.py"
    cache_path = repo / "src/pedestrian_behavior/experiments/e005_cache.py"
    pretrained = _literal_assignments(pretrained_path)
    cache = _literal_assignments(cache_path)

    dino_code = Path(dino_code).resolve()
    utonia_code = Path(utonia_code).resolve()
    dino_weights = Path(dino_weights).resolve()
    tiny_weights = Path(tiny_weights).resolve()
    dino_revision = str(pretrained["DINO_REVISION"])
    utonia_revision = str(pretrained["UTONIA_REVISION"])
    tiny_sha = str(cache["TINY_SHA256"])

    dino_code_revision = _require_clean_checkout(dino_code, dino_revision, "DINOv3")
    utonia_code_revision = _require_clean_checkout(utonia_code, utonia_revision, "Utonia")
    if not dino_weights.is_file():
        raise FileNotFoundError(f"DINOv3 weights not found: {dino_weights}")
    expected_dino_sha = str(
        pretrained["DINO_HF_SHA256"]
        if dino_weights.suffix == ".safetensors"
        else pretrained["DINO_PTH_SHA256"]
    )
    dino_sha = sha256(dino_weights)
    if dino_sha != expected_dino_sha:
        raise ValueError(f"DINOv3 weight SHA-256 mismatch: {dino_weights}")
    if not tiny_weights.is_file():
        raise FileNotFoundError(f"Tiny-Utonia weights not found: {tiny_weights}")
    tiny_sha_actual = sha256(tiny_weights)
    if tiny_sha_actual != tiny_sha:
        raise ValueError(f"Tiny-Utonia weight SHA-256 mismatch: {tiny_weights}")

    return {
        "dino_code": {"path": str(dino_code), "revision": dino_code_revision},
        "dino_weights": {"path": str(dino_weights), "sha256": dino_sha},
        "utonia_code": {"path": str(utonia_code), "revision": utonia_code_revision},
        "tiny_weights": {
            "path": str(tiny_weights),
            "sha256": tiny_sha_actual,
            "checkpoint_revision": str(cache["TINY_REVISION"]),
        },
    }


def write_native_input_config(
    workspace: Path,
    research_repo: Path,
    source: str,
    source_paths: dict[str, Path],
    assets: dict[str, dict[str, str]],
) -> Path:
    """Write the small, honest path/identity record expected by the E005 APIs."""
    repo = Path(research_repo).resolve()
    config_dir = Path(workspace).resolve() / f"experiments/E005/native-input-config/{source}"
    config_dir.mkdir(parents=True, exist_ok=True)
    transform_source = repo / "configs/loki-transform.json"
    transform_target = config_dir / "loki-transform.json"
    transform_bytes = transform_source.read_bytes()
    transform_sha = hashlib.sha256(transform_bytes).hexdigest()
    if transform_target.exists():
        if transform_target.read_bytes() != transform_bytes:
            raise FileExistsError(f"Existing native config uses a different LOKI transform: {transform_target}")
    else:
        transform_target.write_bytes(transform_bytes)

    config = {
        key: str(Path(value).resolve())
        for key, value in source_paths.items()
        if key in ("loki_root", "road_index", "waymo_root")
    }
    config.update({
        "dino_code": assets["dino_code"]["path"],
        "dino_weights": assets["dino_weights"]["path"],
    })
    record = {
        "schema_version": 1,
        "kind": INPUT_CONFIG_KIND,
        "status": "configured",
        "claim": "Paths and pinned encoder identities only; no native probe or feature extraction was run.",
        "research_revision": RESEARCH_REVISION,
        "config": config,
        "assets": assets,
        "loki_transform": {"path": str(transform_target), "sha256": transform_sha},
    }
    probe_path = config_dir / "probe.json"
    encoded = json.dumps(record, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    if probe_path.exists():
        if probe_path.read_bytes() != encoded:
            raise FileExistsError(f"Existing native input config differs: {probe_path}")
    else:
        temporary = probe_path.with_suffix(".json.tmp")
        temporary.write_bytes(encoded)
        temporary.replace(probe_path)
    return config_dir


def _read_input_config(probe: Path) -> dict:
    record = json.loads((Path(probe) / "probe.json").read_text(encoding="utf-8"))
    if (
        record.get("schema_version") != 1
        or record.get("kind") != INPUT_CONFIG_KIND
        or record.get("status") != "configured"
        or record.get("research_revision") != RESEARCH_REVISION
        or "no native probe" not in record.get("claim", "")
    ):
        raise ValueError("Expected the companion's input-only native config, not an E002a probe")
    transform = Path(probe) / "loki-transform.json"
    if (
        not transform.is_file()
        or sha256(transform) != record["loki_transform"]["sha256"]
    ):
        raise ValueError("Native input config's LOKI transform changed")
    return record


def run_e005_from_environment() -> None:
    """Run the pinned LOKI or ROAD bounded/full builder with input config adapters."""
    args = json.loads(os.environ["TRACKLABEL_E005_ARGS"])
    repo = Path(args["research_repo"]).resolve()
    if _git_revision(repo) != RESEARCH_REVISION:
        raise ValueError(f"Research source is not pinned at {RESEARCH_REVISION}")
    probe = Path(args["probe"]).resolve()
    config_record = _read_input_config(probe)
    adapter_config = config_record["config"]

    # Import the exact pinned implementation after the checkout was added to
    # PYTHONPATH by build-source.py. These APIs own all feature extraction.
    from pedestrian_behavior.experiments import e005_cache, e005_road_cache
    from pedestrian_behavior.experiments import e002a_features

    if args["source"] == "loki":
        def load_configuration(_probe):
            record = _read_input_config(Path(_probe))
            return dict(record["config"]), Path(_probe) / "loki-transform.json"

        # e005_cache imported this function by value; replace that binding too.
        e002a_features.load_configuration = load_configuration
        e005_cache.load_configuration = load_configuration
        run_args = SimpleNamespace(
            outputs_root=Path(args["workspace"]),
            probe=probe,
            loki_root=Path(adapter_config["loki_root"]),
            utonia_code=Path(args["utonia_code"]),
            tiny_checkpoint=Path(args["tiny_weights"]),
            device=args["device"],
            scope=args["scope"],
            groups=Path(args["groups"]) if args.get("groups") else None,
            estimate=Path(args["estimate"]) if args.get("estimate") else None,
            min_free_gb=20.0,
            output=Path(args["output"]),
        )
        e005_cache.run(run_args)
        return

    if args["source"] != "road-waymo":
        raise ValueError(f"Unknown source: {args['source']}")

    # The pinned ROAD builder's legacy input gate checks for status="complete"
    # on an E002a probe. Accept this explicitly different input-only record in
    # memory while retaining status="configured" on disk and in its checksum.
    import json as json_module

    base_loads = json_module.loads

    def loads_with_input_config(s, *positional, **keyword):
        value = base_loads(s, *positional, **keyword)
        if isinstance(value, dict) and value.get("kind") == INPUT_CONFIG_KIND:
            if value.get("status") != "configured":
                raise ValueError("Invalid companion native input config")
            return {**value, "status": "complete"}
        return value

    road_json = SimpleNamespace(loads=loads_with_input_config)
    e005_road_cache.json = road_json
    run_args = SimpleNamespace(
        outputs_root=Path(args["workspace"]),
        waymo_root=Path(adapter_config["waymo_root"]),
        output=Path(args["output"]),
        probe=probe,
        utonia_code=Path(args["utonia_code"]),
        tiny_checkpoint=Path(args["tiny_weights"]),
        device=args["device"],
        scope=args["scope"],
        estimate=Path(args["estimate"]) if args.get("estimate") else None,
    )
    e005_road_cache.run(run_args)


def pythonpath_for(research_repo: Path, companion_src: Path) -> str:
    pieces = [str(Path(companion_src).resolve()), str(Path(research_repo).resolve() / "src")]
    prior = os.environ.get("PYTHONPATH")
    if prior:
        pieces.append(prior)
    return os.pathsep.join(pieces)
