"""Fit the paper's Euro-PVI classifier budgets on saved frozen embeddings."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-manifest", type=Path, required=True)
    parser.add_argument("--fold-plan", type=Path, required=True)
    parser.add_argument("--budget-reference", type=Path, required=True,
                        help="Directory holding the saved per-fold subset plans")
    parser.add_argument("--qwen-report", type=Path, help="Include the saved Qwen baseline and regenerate the paper figure")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args()

    from tracklabel.adaptation import run_adaptation

    run_adaptation(**vars(args))


if __name__ == "__main__":
    main()
