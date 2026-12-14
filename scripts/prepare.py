"""Preflight frozen E001, E001b and E005 source artifacts without exporting copies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tracklabel.datasets.source import SourceTracks, source_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, default=Path("paths.toml"))
    parser.add_argument("--source", choices=("road-waymo", "loki", "joint"), required=True)
    parser.add_argument("--split", choices=("training", "validation", "both"), default="both")
    parser.add_argument("--arm", choices=("g", "g-rgb", "g-utonia", "g-rgb-utonia"), default="g-rgb-utonia")
    args = parser.parse_args()
    splits = ("training", "validation") if args.split == "both" else (args.split,)
    rows = []
    sources = ("road-waymo", "loki") if args.source == "joint" else (args.source,)
    for source in sources:
        cache, collection, setup, bbox = source_paths(args.paths, source)
        for split in splits:
            tracks = SourceTracks(cache, collection, setup, bbox, split, arm=args.arm)
            try:
                rows.append({"dataset": tracks.dataset, "split": split, "tracks": len(tracks),
                             "arm": args.arm, "cache_manifest_sha256": tracks.cache.manifest_sha256,
                             "cache_array_bytes": tracks.cache.record["payload_bytes"],
                             "first_locator": tracks.entries[0]["locator"]})
            finally:
                tracks.close()
    print(json.dumps({"status": "ready", "source": rows}, indent=2))


if __name__ == "__main__":
    main()
