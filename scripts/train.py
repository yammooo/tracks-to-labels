"""Fit the paper model on a frozen full source cache."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, default=Path("paths.toml"))
    parser.add_argument("--config", type=Path, default=Path("configs/source.toml"))
    parser.add_argument("--source", choices=("road-waymo", "loki", "joint"), required=True)
    parser.add_argument("--inputs", choices=("track", "track-rgb", "track-lidar", "full"), default="full")
    parser.add_argument("--temporal", choices=("bilstm", "framewise"), default="bilstm")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--custom", action="store_true",
                        help="Allow non-paper batch sizes and source/model combinations")
    parser.add_argument("--smoke", action="store_true", help="Run one optimizer update and bounded validation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from tracklabel.training import train

    train(args)


if __name__ == "__main__":
    main()
