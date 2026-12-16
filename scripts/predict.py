"""Predict Euro-PVI behavior with the paper ROAD model or a newly trained checkpoint."""

import argparse
from pathlib import Path

from tracklabel.inference import predict_custom, predict_road


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, default=Path("paths.toml"))
    parser.add_argument("--config", type=Path, default=Path("configs/road-euro-pvi.toml"),
                        help="Pinned ROAD paper configuration")
    parser.add_argument("--checkpoint", type=Path,
                        help="Trainer checkpoint for custom inference on Euro-PVI")
    parser.add_argument("--batch-tracks", type=int, default=2,
                        help="Tracks per GPU inference batch when using --checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+", help="Run a smoke check on specified sequences, such as train/0067")
    args = parser.parse_args()
    if args.checkpoint:
        predict_custom(args.paths, args.checkpoint, args.output, args.sequences, args.batch_tracks)
    else:
        predict_road(args.paths, args.config, args.output, args.sequences)


if __name__ == "__main__":
    main()
