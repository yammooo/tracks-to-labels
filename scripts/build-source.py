"""Build or reuse the pinned E001/E001b preparations and frozen E005 caches."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib


REPRODUCTION_ROOT = Path(__file__).resolve().parents[1]
COMPANION_SRC = REPRODUCTION_ROOT / "src"
sys.path.insert(0, str(COMPANION_SRC))

from tracklabel.source_preparation import (  # noqa: E402
    pythonpath_for,
    sha256,
    validate_encoder_assets,
    validate_research_checkout,
    write_native_input_config,
)


SOURCES = ("road-waymo", "loki")
E005_FORMAT = "e005-loki-spatial-v1"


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
        "research_repo": _config_path(path_file, "native", "research_repo"),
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


def _check_research_checkout(path: Path) -> Path:
    path = validate_research_checkout(path)
    if not (path / "uv.lock").is_file():
        raise FileNotFoundError(f"Pinned research checkout has no uv.lock: {path}")
    return path


def _hash_or_none(path: Path) -> str | None:
    return sha256(path) if path.is_file() else None


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_collection(path: Path, source: str) -> dict:
    manifest_path = path / "manifest.json"
    audit_path = path / "audit.json"
    if not manifest_path.is_file() or not audit_path.is_file():
        raise FileExistsError(f"Existing E001 collection is incomplete; preserving it: {path}")
    manifest = _load_json(manifest_path)
    if manifest.get("status") != "complete" or manifest.get("dataset") != source:
        raise ValueError(f"E001 collection is incomplete or belongs to another dataset: {path}")
    return manifest


def _validate_setup(path: Path, collection: Path, source: str) -> dict:
    setup_path = path / "setup.json"
    if not setup_path.is_file():
        raise FileExistsError(f"Existing E001 setup is incomplete; preserving it: {path}")
    setup = _load_json(setup_path)
    collection_sha = _hash_or_none(collection / "manifest.json")
    if (
        setup.get("status") != "complete"
        or setup.get("experiment") != "E001"
        or setup.get("dataset") != source
        or setup.get("collection", {}).get("manifest_sha256") != collection_sha
    ):
        raise ValueError(f"E001 setup does not match the collection: {path}")
    return setup


def _validate_bbox(path: Path, collection: Path, setup_path: Path, source: str) -> dict:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise FileExistsError(f"Existing E001b extension is incomplete; preserving it: {path}")
    record = _load_json(manifest_path)
    if (
        record.get("status") != "complete"
        or record.get("experiment") != "E001b"
        or record.get("dataset") != source
        or record.get("collection", {}).get("manifest_sha256") != _hash_or_none(collection / "manifest.json")
        or record.get("setup", {}).get("sha256") != _hash_or_none(setup_path)
    ):
        raise ValueError(f"E001b extension does not match the frozen E001 inputs: {path}")
    return record


def _run_research(repo: Path, python: Path | None, args: list[str]) -> None:
    if python is None:
        command = ["uv", "run", "--locked", "--extra", "cpu", "python", *args]
    else:
        command = [str(python), *args]
    environment = os.environ.copy()
    previous = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = str(repo / "src") + (os.pathsep + previous if previous else "")
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=repo, env=environment, check=True)


def _python_argument(value: Path | None, *, required: bool) -> Path | None:
    if value is None:
        if required:
            raise ValueError("Pass --python with the pinned extractor environment's Python executable")
        return None
    value = value.expanduser().absolute()
    if not value.is_file() or not os.access(value, os.X_OK):
        raise FileNotFoundError(f"Python executable not found or not executable: {value}")
    return value


def build_tracks(args) -> None:
    paths = _load_paths(args.paths)
    repo = _check_research_checkout(paths["research_repo"])
    workspace = args.workspace.expanduser().resolve()
    python = _python_argument(args.python, required=False)
    sources = SOURCES if args.source == "both" else (args.source,)

    for source in sources:
        _check_native_paths(paths, source)
        native_input = paths["road_index"] if source == "road-waymo" else paths["loki_root"]
        collection = workspace / f"experiments/E001/reader-preparation/{source}"
        setup_dir = workspace / f"experiments/E001/data-setup/{source}"
        setup_path = setup_dir / "setup.json"
        bbox = workspace / f"experiments/E001b/bbox-native/{source}"
        collection.parent.mkdir(parents=True, exist_ok=True)
        setup_dir.parent.mkdir(parents=True, exist_ok=True)
        bbox.parent.mkdir(parents=True, exist_ok=True)

        if collection.exists():
            _validate_collection(collection, source)
            print(f"Reusing complete E001 collection: {collection}", flush=True)
        else:
            command = [
                "-m", "pedestrian_behavior.data.preparation", "--dataset", source,
                "--input", str(native_input), "--output", str(collection),
            ]
            if source == "road-waymo":
                command.extend(("--waymo-root", str(paths["waymo_root"])))
            else:
                command.extend(("--loki-transform", str(repo / "configs/loki-transform.json")))
            _run_research(repo, python, command)
            _validate_collection(collection, source)

        if setup_dir.exists():
            _validate_setup(setup_dir, collection, source)
            print(f"Reusing complete E001 setup: {setup_dir}", flush=True)
        else:
            _run_research(repo, python, [
                "-m", "pedestrian_behavior.experiments.e001", "--collection", str(collection),
                "--native-input", str(native_input), "--output", str(setup_dir),
            ])
            _validate_setup(setup_dir, collection, source)

        if bbox.exists():
            _validate_bbox(bbox, collection, setup_path, source)
            print(f"Reusing complete E001b extension: {bbox}", flush=True)
        else:
            command = [
                "scripts/prepare-e001b.py", "--collection", str(collection), "--setup", str(setup_path),
                "--native-input", str(native_input), "--output", str(bbox),
            ]
            if source == "road-waymo":
                command.extend(("--waymo-root", str(paths["waymo_root"])))
            _run_research(repo, python, command)
            _validate_bbox(bbox, collection, setup_path, source)
        print(f"{source}: E001 tracks/setup and E001b native boxes ready", flush=True)


def _verify_prepared(workspace: Path, source: str) -> tuple[Path, Path, Path]:
    collection = workspace / f"experiments/E001/reader-preparation/{source}"
    setup_dir = workspace / f"experiments/E001/data-setup/{source}"
    setup_path = setup_dir / "setup.json"
    bbox = workspace / f"experiments/E001b/bbox-native/{source}"
    _validate_collection(collection, source)
    _validate_setup(setup_dir, collection, source)
    _validate_bbox(bbox, collection, setup_path, source)
    return collection, setup_path, bbox


def _cache_output(workspace: Path, source: str, scope: str) -> Path:
    name = "road-waymo" if source == "road-waymo" else "loki"
    return workspace / f"experiments/E005/{name}-cache-{scope}"


def _validate_cache(path: Path, source: str, scope: str, collection: Path, setup: Path) -> dict:
    manifest_path = path / "manifest.json"
    tracks_path = path / "tracks.json"
    if not manifest_path.is_file() or not tracks_path.is_file():
        raise FileExistsError(f"Existing E005 cache is incomplete; preserving it: {path}")
    record = _load_json(manifest_path)
    expected_status = "complete" if scope == "full" else "bounded-native-check"
    if record.get("status") != expected_status:
        raise ValueError(f"Existing E005 cache has status {record.get('status')!r}, expected {expected_status!r}: {path}")
    if source == "road-waymo":
        if record.get("dataset") != source:
            raise ValueError(f"E005 cache dataset mismatch: {path}")
        population = record.get("population", {})
    else:
        if record.get("dataset") != source or record.get("format") != E005_FORMAT:
            raise ValueError(f"E005 cache dataset/format mismatch: {path}")
        population = record.get("population", {})
    if (
        population.get("manifest_sha256") != _hash_or_none(collection / "manifest.json")
        or population.get("setup_sha256") != _hash_or_none(setup)
        or record.get("tracks_sha256") != _hash_or_none(tracks_path)
    ):
        raise ValueError(f"E005 cache provenance differs from prepared E001 inputs: {path}")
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


def _run_cache(python: Path, repo: Path, workspace: Path, args: dict) -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = pythonpath_for(repo, COMPANION_SRC)
    environment["TRACKLABEL_E005_ARGS"] = json.dumps(args, sort_keys=True)
    adapter = "from tracklabel.source_preparation import run_e005_from_environment; run_e005_from_environment()"
    command = [str(python), "-c", adapter]
    print("$ " + " ".join(command) + f"  # {args['source']} E005 {args['scope']}", flush=True)
    subprocess.run(command, cwd=repo, env=environment, check=True)


def build_cache(args) -> None:
    paths = _load_paths(args.paths, include_encoders=True)
    repo = _check_research_checkout(paths["research_repo"])
    python = _python_argument(args.python, required=True)
    workspace = args.workspace.expanduser().resolve()
    sources = SOURCES if args.source == "both" else (args.source,)
    if args.groups is not None and args.source == "road-waymo":
        raise ValueError("--groups applies only to LOKI bounded caches")
    if args.groups is not None and args.scope == "full":
        raise ValueError("--groups is for bounded verification; full caches use their matching bounded estimate")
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
                    f"Full E005 build needs the matching bounded estimate: {estimate_path}. "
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
                raise ValueError(f"Bounded E005 estimate does not match {source} prepared inputs: {estimate_path}")
            estimate = str(estimate_path)

        if output.exists():
            _validate_cache(output, source, args.scope, collection, setup_path)
            print(f"Reusing complete E005 {args.scope} cache: {output}", flush=True)
            continue

        source_keys = ("road_index", "waymo_root") if source == "road-waymo" else ("loki_root",)
        source_paths = {key: paths[key] for key in source_keys}
        assets = validate_encoder_assets(
            repo, paths["dino_code"], paths["dino_weights"], paths["utonia_code"], paths["tiny_weights"]
        )
        probe = write_native_input_config(workspace, repo, source, source_paths, assets)
        output.parent.mkdir(parents=True, exist_ok=True)
        if source == "loki" and args.groups is not None:
            # The pinned builder records selected groups in its own manifest.
            groups_value = str(groups_path)
        else:
            groups_value = None
        run_args = {
            "research_repo": str(repo),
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
        _run_cache(python, repo, workspace, run_args)
        record = _validate_cache(output, source, args.scope, collection, setup_path)
        if source == "road-waymo" and args.scope == "bounded" and record.get("verified") is not True:
            raise ValueError("Bounded ROAD E005 cache did not pass the builder's parity check")
        print(f"{source}: E005 {args.scope} cache ready: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)

    tracks = subparsers.add_parser("tracks", help="Build or reuse E001 tracks, setup, and E001b native boxes")
    tracks.add_argument("--paths", type=Path, default=Path("paths.toml"))
    tracks.add_argument("--workspace", type=Path, required=True, help="Outputs root holding experiments/E001, E001b, and E005")
    tracks.add_argument("--source", choices=("road-waymo", "loki", "both"), required=True)
    tracks.add_argument("--python", type=Path, help="Optional Python executable for the pinned research checkout")
    tracks.set_defaults(func=build_tracks)

    cache = subparsers.add_parser("cache", help="Build a bounded estimate or full frozen E005 spatial cache")
    cache.add_argument("--paths", type=Path, default=Path("paths.toml"))
    cache.add_argument("--workspace", type=Path, required=True, help="Outputs root with complete E001/E001b preparations")
    cache.add_argument("--source", choices=("road-waymo", "loki", "both"), required=True)
    cache.add_argument("--scope", choices=("bounded", "full"), default="bounded")
    cache.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cache.add_argument("--python", type=Path, required=True, help="Python executable in the pinned E005 extractor environment")
    cache.add_argument("--groups", type=Path, help="JSON list of LOKI groups for a bounded verification build")
    cache.add_argument("--estimate", type=Path, help="Matching bounded manifest for a full build; defaults beside the full cache")
    cache.set_defaults(func=build_cache)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
