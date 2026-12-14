"""Replay the Euro-PVI results from saved predictions and timing records."""

import argparse
from pathlib import Path

from tracklabel.budgets import replay_budgets
from tracklabel.timing import replay_timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", choices=("all", "budgets", "timing"))
    parser.add_argument("--inputs", type=Path, required=True, help="Artifact directory")
    parser.add_argument("--output", type=Path, required=True, help="Directory for generated results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.result in ("all", "budgets"):
        replay_budgets(args.inputs, args.output)
    if args.result in ("all", "timing"):
        replay_timing(args.inputs, args.output)


if __name__ == "__main__":
    main()
