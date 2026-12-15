"""Replay the paper results from saved predictions and timing records."""

import argparse
from pathlib import Path

from tracklabel.ablations import replay_modalities, replay_temporal
from tracklabel.baselines import replay_baselines
from tracklabel.budgets import replay_budgets
from tracklabel.supplement import replay_class_coverage, replay_source_transfer
from tracklabel.timing import replay_timing
from tracklabel.workload import replay_workload


REPLAYS = {
    "budgets": replay_budgets,
    "timing": replay_timing,
    "temporal": replay_temporal,
    "modalities": replay_modalities,
    "baselines": replay_baselines,
    "workload": replay_workload,
    "source-transfer": replay_source_transfer,
    "class-coverage": replay_class_coverage,
}
GROUPS = {
    "all": ("budgets", "timing"),
    "tables": ("temporal", "modalities", "baselines", "workload", "source-transfer", "class-coverage"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", choices=(*GROUPS, *REPLAYS))
    parser.add_argument("--inputs", type=Path, required=True, help="Artifact directory")
    parser.add_argument("--output", type=Path, required=True, help="Directory for generated results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for result in GROUPS.get(args.result, (args.result,)):
        REPLAYS[result](args.inputs, args.output)


if __name__ == "__main__":
    main()
