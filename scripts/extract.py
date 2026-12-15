"""Extract the three paper checkpoints' Euro-PVI logits and 128-D features."""

import argparse
from pathlib import Path

from tracklabel.extraction import extract_euro_pvi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, default=Path("paths.toml"))
    parser.add_argument("--config", type=Path, default=Path("configs/euro-pvi-extract.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+",
                        help="Smoke-test selected sequences, such as train/0067")
    parser.add_argument("--fit-heads", action="store_true", help="Fit and score the paper heads after full extraction")
    args = parser.parse_args()
    extract_euro_pvi(args.paths, args.config, args.output, args.sequences, fit_heads=args.fit_heads)


if __name__ == "__main__":
    main()
