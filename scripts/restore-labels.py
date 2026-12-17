"""Restore source replay labels from a locally prepared native workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np


from tracklabel import evaluation
from tracklabel.native_source.data.preparation import checksum, load_manifest, load_track
from tracklabel.native_source.population import targets


PUBLIC_SOURCE_FILES = tuple(
    Path("source/modalities") / source / f"{model}.npz"
    for source in ("road-waymo", "loki")
    for model in ("full", "track", "track-rgb", "track-lidar")
) + tuple(
    Path("source/temporal") / source / "framewise.npz"
    for source in ("road-waymo", "loki")
) + tuple(Path("source/transfer") / model / f"{validation}.npz"
          for model, validation in (
              ("road-waymo", "loki"), ("loki", "road-waymo"),
              ("joint", "road-waymo"), ("joint", "loki"),
          ))


def _validation_tracks(workspace: Path, source: str) -> dict[str, dict]:
    collection = workspace / "tracks" / source
    setup_path = workspace / "splits" / source / "setup.json"
    manifest = load_manifest(collection)
    setup = json.loads(setup_path.read_text(encoding="utf-8"))
    if (manifest.get("dataset") != source or setup.get("status") != "complete"
            or setup.get("stage") != "native-tracks-v1" or setup.get("dataset") != source
            or setup.get("collection", {}).get("manifest_sha256") != checksum(collection / "manifest.json")):
        raise ValueError(f"Incomplete or mismatched {source} native workspace: {workspace}")

    verified_overrides = setup.get("native_audit", {}).get("verified_overrides", ())
    known_archives = set(manifest["tracks"])
    by_key = {}
    for entry in setup["tracks"]:
        if entry.get("split") != "validation":
            continue
        archive_name = entry.get("archive")
        if archive_name not in known_archives or entry.get("exclusions"):
            raise ValueError(f"Invalid validation track entry in {source} setup: {entry}")
        group = entry.get("group")
        if not isinstance(group, str) or not group or setup.get("groups", {}).get(group) != "validation":
            raise ValueError(f"Invalid validation group in {source} setup: {entry}")

        metadata, _ = load_track(collection / "tracks" / archive_name)
        locator = metadata["track_locator"]
        identity = json.loads(locator)
        expected_group = identity.get("clip") if source == "road-waymo" else identity.get("scenario")
        if locator != entry.get("locator") or group != expected_group:
            raise ValueError(f"Native validation track identity mismatch: {archive_name}")
        labels, valid = targets(metadata, source, verified_overrides)
        if len(labels) != entry.get("slots") or not valid.any():
            raise ValueError(f"Native validation labels have an invalid length or no valid frames: {locator}")
        key = hashlib.sha256(locator.encode("utf-8")).hexdigest()
        if key in by_key:
            raise ValueError(f"Duplicate hashed native track key: {key}")
        by_key[key] = {
            "locator": locator,
            "group": group,
            "targets": labels,
            "gt_valid": valid,
        }
    if not by_key:
        raise ValueError(f"No validation tracks in {source} native workspace")
    return by_key


def _read_public_archive(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"logits", "offsets", "track_keys"}:
            raise ValueError(f"{path} must contain only logits, offsets, and track_keys")
        logits = archive["logits"]
        offsets = archive["offsets"]
        raw_keys = archive["track_keys"]

    if logits.ndim != 2 or logits.shape[1] != 4 or logits.dtype.kind != "f" or not np.isfinite(logits).all():
        raise ValueError(f"{path} has invalid four-state logits")
    if (offsets.ndim != 1 or offsets.dtype.kind not in "iu" or len(offsets) < 2
            or offsets[0] != 0 or offsets[-1] != len(logits)):
        raise ValueError(f"{path} has invalid track offsets")
    offsets = offsets.astype(np.int64, copy=False)
    if (np.diff(offsets) <= 0).any():
        raise ValueError(f"{path} offsets must have a positive length for each track")
    if raw_keys.ndim != 1 or raw_keys.dtype.kind not in "SU" or len(raw_keys) != len(offsets) - 1:
        raise ValueError(f"{path} track_keys must be one string per track")

    keys = raw_keys.astype(str).tolist()
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path} contains duplicate track keys")
    return logits, offsets, keys


def _restore_archive(public_path: Path, output_path: Path, native_tracks: dict[str, dict]) -> None:
    logits, offsets, keys = _read_public_archive(public_path)
    if set(keys) != set(native_tracks):
        missing = len(set(native_tracks) - set(keys))
        unknown = len(set(keys) - set(native_tracks))
        raise ValueError(f"{public_path} track population differs from native validation data: "
                         f"{missing} missing, {unknown} unknown")

    rows = []
    for index, key in enumerate(keys):
        start, end = offsets[index:index + 2]
        native = native_tracks[key]
        if end - start != len(native["targets"]):
            raise ValueError(f"{public_path} timeline length differs for {native['locator']}")
        rows.append({**native, "logits": logits[start:end]})
    evaluation.save_predictions(output_path, rows)


def restore_inputs(inputs: Path, workspace: Path, output: Path) -> int:
    """Copy a public replay tree and restore source labels in the new copy."""
    inputs, workspace, output = (Path(path).expanduser().resolve() for path in (inputs, workspace, output))
    if not inputs.is_dir():
        raise FileNotFoundError(f"Public replay input directory not found: {inputs}")
    if output.exists():
        raise FileExistsError(f"Preserving existing output directory: {output}")
    if output == inputs or inputs in output.parents:
        raise ValueError("Output must be outside the public replay input directory")

    observed_files = {
        path.relative_to(inputs).as_posix()
        for path in (inputs / "source").rglob("*.npz")
    }
    expected_files = {path.as_posix() for path in PUBLIC_SOURCE_FILES}
    if observed_files != expected_files:
        missing = sorted(expected_files - observed_files)
        unexpected = sorted(observed_files - expected_files)
        raise ValueError(f"Unexpected public source archive set; missing={missing}, unexpected={unexpected}")

    native_tracks = {
        "road-waymo": _validation_tracks(workspace, "road-waymo"),
        "loki": _validation_tracks(workspace, "loki"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.restore-", dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        shutil.copytree(inputs, staged, ignore=shutil.ignore_patterns("source", "SHA256SUMS", "README.md"))
        for relative in PUBLIC_SOURCE_FILES:
            # Transfer archives are named after the validation dataset.
            source = relative.stem if relative.parts[1] == "transfer" else relative.parent.name
            _restore_archive(inputs / relative, staged / relative, native_tracks[source])
        staged.rename(output)
    return len(PUBLIC_SOURCE_FILES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Public paper replay directory")
    parser.add_argument("--workspace", type=Path, required=True,
                        help="Workspace created by build-source.py tracks")
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory for the reconstructed full replay input")
    args = parser.parse_args()
    count = restore_inputs(args.inputs, args.workspace, args.output)
    print(f"Restored labels in {count} source archives: {args.output}")


if __name__ == "__main__":
    main()
