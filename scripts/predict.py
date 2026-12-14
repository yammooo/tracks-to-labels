"""Reproduce the ROAD checkpoint's zero-fit predictions on Euro-PVI."""

import argparse
from pathlib import Path

from tracklabel.inference import predict_road


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, default=Path("paths.toml"))
    parser.add_argument("--config", type=Path, default=Path("configs/road-euro-pvi.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+", help="Run a smoke check on specified sequences, such as train/0067")
    args = parser.parse_args()
    predict_road(args.paths, args.config, args.output, args.sequences)


if __name__ == "__main__":
    main()
