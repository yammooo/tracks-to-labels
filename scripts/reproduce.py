"""Replay the paper results from saved predictions and timing records."""

import argparse
from functools import partial
from pathlib import Path

from tracklabel.ablations import replay_modalities, replay_temporal
from tracklabel.baselines import qwen_at_60, replay_baselines
from tracklabel.budgets import replay_budgets
from tracklabel.supplement import replay_class_coverage, replay_direct_transfer, replay_source_transfer
from tracklabel.timing import replay_timing
from tracklabel.workload import replay_workload


def budgets(inputs, output):
    replay_budgets(inputs, output, qwen_errors=qwen_at_60(inputs))


def supplement(inputs, output):
    replay_source_transfer(inputs, output / "supplement")
    replay_class_coverage(inputs, output / "supplement")


def euro_pvi(inputs, output):
    budgets(inputs, output)
    for replay in (replay_direct_transfer, replay_temporal, replay_modalities):
        replay(inputs, output, euro_only=True)
    replay_baselines(inputs, output)
    replay_timing(inputs, output)
    replay_workload(inputs, output)
    replay_class_coverage(inputs, output / "supplement")


REPLAYS = {
    "euro-pvi": euro_pvi,
    "budgets": budgets,
    "calibration": partial(replay_budgets, calibration_only=True),
    "direct-transfer": replay_direct_transfer,
    "timing": replay_timing,
    "temporal": replay_temporal,
    "modalities": replay_modalities,
    "baselines": replay_baselines,
    "workload": replay_workload,
    "supplement": supplement,
    "source-transfer": replay_source_transfer,
    "class-coverage": replay_class_coverage,
}
ALL = ("budgets", "direct-transfer", "temporal", "modalities", "baselines", "timing",
       "workload", "supplement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", choices=("all", *REPLAYS))
    parser.add_argument("--inputs", type=Path, required=True, help="Artifact directory")
    parser.add_argument("--output", type=Path, required=True, help="Directory for generated results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for result in ALL if args.result == "all" else (args.result,):
        REPLAYS[result](args.inputs, args.output)


if __name__ == "__main__":
    main()
