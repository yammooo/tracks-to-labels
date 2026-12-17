"""Build or reuse source tracks, boxes, and frozen spatial feature caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tomllib


REPRODUCTION_ROOT = Path(__file__).resolve().parents[1]
COMPANION_SRC = REPRODUCTION_ROOT / "src"
sys.path.insert(0, str(COMPANION_SRC))

from tracklabel.source_preparation import (  # noqa: E402
    sha256,
    validate_encoder_assets,
    write_native_input_config,
)


SOURCES = ("road-waymo", "loki")
SPATIAL_FORMAT = "spatial-features-v1"


def _config_path(path_file: Path, table: str, key: str, *, required: bool = True) -> Path | None:
    with path_file.open("rb") as stream:
        config = tomllib.load(stream)
    value = config.get(table, {}).get(key)
    if value is None:
        if required:
            raise ValueError(f"Missing [{table}].{key} in {path_file}")
        return None
    value_path = Path(value).expanduser()
    return (value_path if value_path.is_absolute() else path_file.resolve().parent / value_path).resolve()


def _load_paths(path_file: Path, *, include_encoders: bool = False) -> dict[str, Path]:
    path_file = path_file.resolve()
    if not path_file.is_file():
        raise FileNotFoundError(f"Paths file not found: {path_file}")
    result = {
        "road_index": _config_path(path_file, "native", "road_index", required=False),
        "waymo_root": _config_path(path_file, "native", "waymo_root", required=False),
        "loki_root": _config_path(path_file, "native", "loki_root", required=False),
    }
    if include_encoders:
        result.update(
            dino_code=_top_level_path(path_file, "dino_code"),
            dino_weights=_top_level_path(path_file, "dino_weights"),
            utonia_code=_top_level_path(path_file, "utonia_code"),
            tiny_weights=_top_level_path(path_file, "tiny_weights"),
        )
    return result


def _top_level_path(path_file: Path, key: str) -> Path:
    with path_file.open("rb") as stream:
        config = tomllib.load(stream)
    value = config.get(key)
    if value is None:
        raise ValueError(f"Missing top-level {key} in {path_file}")
    value_path = Path(value).expanduser()
    return (value_path if value_path.is_absolute() else path_file.resolve().parent / value_path).resolve()


def _check_native_paths(paths: dict[str, Path], source: str) -> None:
    keys = ("road_index", "waymo_root") if source == "road-waymo" else ("loki_root",)
    for key in keys:
        path = paths[key]
        if path is None or not path.is_dir():
            raise FileNotFoundError(f"[native].{key} is not a directory: {path}")


def _hash_or_none(path: Path) -> str | None:
    return sha256(path) if path.is_file() else None


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_collection(path: Path, source: str) -> dict:
    manifest_path = path / "manifest.json"
    audit_path = path / "audit.json"
    if not manifest_path.is_file() or not audit_path.is_file():
        raise FileExistsError(f"Existing track collection is incomplete; preserving it: {path}")
    manifest = _load_json(manifest_path)
    if manifest.get("status") != "complete" or manifest.get("dataset") != source:
        raise ValueError(f"track collection is incomplete or belongs to another dataset: {path}")
    return manifest


def _validate_setup(path: Path, collection: Path, source: str) -> dict:
    setup_path = path / "setup.json"
    if not setup_path.is_file():
        raise FileExistsError(f"Existing split plan is incomplete; preserving it: {path}")
    setup = _load_json(setup_path)
    collection_sha = _hash_or_none(collection / "manifest.json")
    if (
        setup.get("status") != "complete"
        or setup.get("stage") != "native-tracks-v1"
        or setup.get("dataset") != source
        or setup.get("collection", {}).get("manifest_sha256") != collection_sha
    ):
        raise ValueError(f"split plan does not match the collection: {path}")
    return setup


def _validate_bbox(path: Path, collection: Path, setup_path: Path, source: str) -> dict:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise FileExistsError(f"Existing box features is incomplete; preserving it: {path}")
    record = _load_json(manifest_path)
    if (
        record.get("status") != "complete"
        or record.get("stage") != "native-boxes-v1"
        or record.get("dataset") != source
        or record.get("collection", {}).get("manifest_sha256") != _hash_or_none(collection / "manifest.json")
        or record.get("setup", {}).get("sha256") != _hash_or_none(setup_path)
    ):
        raise ValueError(f"box features does not match the frozen track inputs: {path}")
    return record


def _python_argument(value: Path) -> Path:
    value = value.expanduser().absolute()
    if not value.is_file() or not os.access(value, os.X_OK):
        raise FileNotFoundError(f"Python executable not found or not executable: {value}")
    return value


def build_tracks(args) -> None:
    from tracklabel.native_source.data.preparation import prepare_collection
    from tracklabel.native_source.datasets import loki, road_waymo
    from tracklabel.native_source.population import setup
    from tracklabel.native_source.prepare_boxes import prepare_bbox_extension

    paths = _load_paths(args.paths)
    workspace = args.workspace.expanduser().resolve()
    sources = SOURCES if args.source == "both" else (args.source,)

    for source in sources:
        _check_native_paths(paths, source)
        native_input = paths["road_index"] if source == "road-waymo" else paths["loki_root"]
        collection = workspace / f"tracks/{source}"
        setup_dir = workspace / f"splits/{source}"
        setup_path = setup_dir / "setup.json"
        bbox = workspace / f"boxes/{source}"
        collection.parent.mkdir(parents=True, exist_ok=True)
        setup_dir.parent.mkdir(parents=True, exist_ok=True)
        bbox.parent.mkdir(parents=True, exist_ok=True)

        if collection.exists():
            _validate_collection(collection, source)
            print(f"Reusing complete track collection: {collection}", flush=True)
        else:
            if source == "road-waymo":
                reader = road_waymo.TrackReader(paths["road_index"], paths["waymo_root"])
            else:
                reader = loki.TrackReader(paths["loki_root"], REPRODUCTION_ROOT / "configs/loki-transform.json")
            prepare_collection(reader, collection)
            _validate_collection(collection, source)

        if setup_dir.exists():
            _validate_setup(setup_dir, collection, source)
            print(f"Reusing complete split plan: {setup_dir}", flush=True)
        else:
            setup(collection, native_input, setup_dir, REPRODUCTION_ROOT / "configs/behavior-overrides.json")
            _validate_setup(setup_dir, collection, source)

        if bbox.exists():
            _validate_bbox(bbox, collection, setup_path, source)
            print(f"Reusing complete box features: {bbox}", flush=True)
        else:
            prepare_bbox_extension(collection, setup_path, native_input, bbox,
                                   paths["waymo_root"] if source == "road-waymo" else None)
            _validate_bbox(bbox, collection, setup_path, source)
        print(f"{source}: tracks and splits and native boxes ready", flush=True)


def _verify_prepared(workspace: Path, source: str) -> tuple[Path, Path, Path]:
    collection = workspace / f"tracks/{source}"
    setup_dir = workspace / f"splits/{source}"
    setup_path = setup_dir / "setup.json"
    bbox = workspace / f"boxes/{source}"
    _validate_collection(collection, source)
    _validate_setup(setup_dir, collection, source)
    _validate_bbox(bbox, collection, setup_path, source)
    return collection, setup_path, bbox


def _cache_output(workspace: Path, source: str, scope: str) -> Path:
    return workspace / f"features/{source}-{scope}"


def _validate_cache(path: Path, source: str, scope: str, collection: Path, setup: Path) -> dict:
    manifest_path = path / "manifest.json"
    tracks_path = path / "tracks.json"
    if not manifest_path.is_file() or not tracks_path.is_file():
        raise FileExistsError(f"Existing cache is incomplete; preserving it: {path}")
    record = _load_json(manifest_path)
    expected_status = "complete" if scope == "full" else "bounded-native-check"
    if record.get("status") != expected_status:
        raise ValueError(f"Existing cache has status {record.get('status')!r}, expected {expected_status!r}: {path}")
    if source == "road-waymo":
        if record.get("dataset") != source:
            raise ValueError(f"cache dataset mismatch: {path}")
        population = record.get("population", {})
    else:
        if record.get("dataset") != source or record.get("format") != SPATIAL_FORMAT:
            raise ValueError(f"cache dataset/format mismatch: {path}")
        population = record.get("population", {})
    if (
        population.get("manifest_sha256") != _hash_or_none(collection / "manifest.json")
        or population.get("setup_sha256") != _hash_or_none(setup)
        or record.get("tracks_sha256") != _hash_or_none(tracks_path)
    ):
        raise ValueError(f"cache provenance differs from prepared track inputs: {path}")
    return record


def _read_groups(groups_path: Path) -> list[str]:
    if not groups_path.is_file():
        raise FileNotFoundError(f"LOKI group list not found: {groups_path}")
    groups = json.loads(groups_path.read_text(encoding="utf-8"))
    if (
        not isinstance(groups, list)
        or not groups
        or any(not isinstance(group, str) or not group for group in groups)
        or len(set(groups)) != len(groups)
    ):
        raise ValueError("--groups must be a nonempty JSON array of unique scenario IDs")
    return groups


def _run_cache(python: Path, workspace: Path, args: dict) -> None:
    environment = os.environ.copy()
    prior = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = str(COMPANION_SRC) + (os.pathsep + prior if prior else "")
    environment["TRACKLABEL_SPATIAL_ARGS"] = json.dumps(args, sort_keys=True)
    adapter = "from tracklabel.source_preparation import run_spatial_from_environment; run_spatial_from_environment()"
    command = [str(python), "-c", adapter]
    print("$ " + " ".join(command) + f"  # {args['source']} {args['scope']}", flush=True)
    subprocess.run(command, cwd=REPRODUCTION_ROOT, env=environment, check=True)


def build_cache(args) -> None:
    paths = _load_paths(args.paths, include_encoders=True)
    python = _python_argument(args.python)
    workspace = args.workspace.expanduser().resolve()
    sources = SOURCES if args.source == "both" else (args.source,)
    if args.groups is not None and args.source != "loki":
        raise ValueError("--groups is only supported for LOKI bounded caches")
    if args.groups is not None and args.scope == "full":
        raise ValueError("--groups is only for bounded verification caches")
    groups_path = args.groups.expanduser() if args.groups is not None else None
    if groups_path is not None and not groups_path.is_absolute():
        groups_path = args.paths.resolve().parent / groups_path
    if groups_path is not None:
        _read_groups(groups_path)

    for source in sources:
        _check_native_paths(paths, source)
        collection, setup_path, _ = _verify_prepared(workspace, source)
        output = _cache_output(workspace, source, args.scope)
        estimate = None
        if args.scope == "full":
            estimate_path = args.estimate.expanduser().resolve() if args.estimate else (
                _cache_output(workspace, source, "bounded") / "manifest.json"
            )
            if not estimate_path.is_file():
                raise FileNotFoundError(
                    f"Full build needs the matching bounded estimate: {estimate_path}. "
                    "Run cache --scope bounded first."
                )
            bounded_record = _load_json(estimate_path)
            if (
                bounded_record.get("status") != "bounded-native-check"
                or bounded_record.get("dataset") != source
                or bounded_record.get("population", {}).get("manifest_sha256")
                != _hash_or_none(collection / "manifest.json")
                or bounded_record.get("population", {}).get("setup_sha256") != _hash_or_none(setup_path)
            ):
                raise ValueError(f"Bounded estimate does not match {source} prepared inputs: {estimate_path}")
            estimate = str(estimate_path)

        if output.exists():
            _validate_cache(output, source, args.scope, collection, setup_path)
            print(f"Reusing complete {args.scope} cache: {output}", flush=True)
            continue

        source_keys = ("road_index", "waymo_root") if source == "road-waymo" else ("loki_root",)
        source_paths = {key: paths[key] for key in source_keys}
        assets = validate_encoder_assets(
            paths["dino_code"], paths["dino_weights"], paths["utonia_code"], paths["tiny_weights"]
        )
        probe = write_native_input_config(workspace, source, source_paths, assets,
                                          REPRODUCTION_ROOT / "configs/loki-transform.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        groups_value = str(groups_path) if groups_path is not None else None
        run_args = {
            "workspace": str(workspace),
            "source": source,
            "scope": args.scope,
            "device": args.device,
            "probe": str(probe),
            "utonia_code": str(paths["utonia_code"]),
            "tiny_weights": str(paths["tiny_weights"]),
            "output": str(output),
            "groups": groups_value,
            "estimate": estimate,
        }
        _run_cache(python, workspace, run_args)
        record = _validate_cache(output, source, args.scope, collection, setup_path)
        if source == "road-waymo" and args.scope == "bounded" and record.get("verified") is not True:
            raise ValueError("Bounded ROAD cache did not pass the builder's parity check")
        print(f"{source}: {args.scope} cache ready: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)

    tracks = subparsers.add_parser("tracks", help="Build or reuse native tracks, setup, and image-box inputs")
    tracks.add_argument("--paths", type=Path, default=Path("paths.toml"))
    tracks.add_argument("--workspace", type=Path, required=True, help="Directory for tracks, splits, boxes, and features")
    tracks.add_argument("--source", choices=("road-waymo", "loki", "both"), required=True)
    tracks.set_defaults(func=build_tracks)

    cache = subparsers.add_parser("cache", help="Build a bounded estimate or full frozen spatial feature cache")
    cache.add_argument("--paths", type=Path, default=Path("paths.toml"))
    cache.add_argument("--workspace", type=Path, required=True, help="Directory containing prepared tracks, splits, and boxes")
    cache.add_argument("--source", choices=("road-waymo", "loki", "both"), required=True)
    cache.add_argument("--scope", choices=("bounded", "full"), default="bounded")
    cache.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cache.add_argument("--python", type=Path, required=True, help="Python executable with pinned CUDA encoder dependencies")
    cache.add_argument("--groups", type=Path, help="JSON list of scenario/clip IDs for a bounded cache")
    cache.add_argument("--estimate", type=Path, help="Matching bounded manifest for a full build; defaults beside the full cache")
    cache.set_defaults(func=build_cache)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
