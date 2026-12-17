"""Verify headline metrics from the published CPU replay."""

import argparse
import csv
import math
from pathlib import Path


EXPECTED_FILES = (
    "figure-3.pdf", "table-1-direct-transfer.csv", "table-2-temporal.csv",
    "table-3-modalities.csv", "table-4-baselines.csv", "table-5-calibration.csv",
    "table-6-timing.csv", "table-6-timing-projection.csv", "workload.csv", "waiting-to-cross.csv",
    "supplement/ltt-per-class.csv",
)


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_row(row, expected):
    for key, value in expected.items():
        actual = float(row[key])
        tolerance = 0 if isinstance(value, int) else 0.00005
        if not math.isclose(actual, value, rel_tol=0, abs_tol=tolerance):
            raise SystemExit(f"{key} expected {value}, got {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--euro-only", action="store_true", help="Check only the Euro-PVI replay")
    args = parser.parse_args()
    root = args.results
    for filename in EXPECTED_FILES + (() if args.euro_only else ("supplement/source-transfer.csv",)):
        if not (root / filename).is_file():
            raise SystemExit(f"Missing {root / filename}")

    workload = {row["label_set"]: row for row in rows(root / "workload.csv")}
    check_row(workload["binary"], {"coverage": .8492, "error": .0276, "skip_tracks": 708})
    check_row(workload["four_state"], {"coverage": .2911, "error": .0364, "skip_tracks": 103})
    waiting, = rows(root / "waiting-to-cross.csv")
    check_row(waiting, {"tracks_with_waiting": 72, "binary_skipped_tracks": 68,
                        "four_state_skipped_tracks": 0, "tracks_without_reference_crossing": 71,
                        "waiting_correctly_accepted_weight": 0})

    direct_transfer = {row["trained_on"]: row for row in rows(root / "table-1-direct-transfer.csv")}
    for model, expected in {
        "ROAD-Waymo": {
            "road-waymo_four_state_f1": .7025, "road-waymo_binary_f1": .8414,
            "loki_four_state_f1": .4976, "loki_binary_f1": .7095,
            "euro_pvi_four_state_f1": .6386, "euro_pvi_binary_f1": .8797,
        },
        "LOKI": {
            "road-waymo_four_state_f1": .5544, "road-waymo_binary_f1": .7817,
            "loki_four_state_f1": .7769, "loki_binary_f1": .8488,
            "euro_pvi_four_state_f1": .5139, "euro_pvi_binary_f1": .8061,
        },
        "Joint": {
            "road-waymo_four_state_f1": .7068, "road-waymo_binary_f1": .8371,
            "loki_four_state_f1": .7607, "loki_binary_f1": .8302,
            "euro_pvi_four_state_f1": .6607, "euro_pvi_binary_f1": .8324,
        },
    }.items():
        if args.euro_only:
            expected = {key: value for key, value in expected.items() if key.startswith("euro_pvi_")}
        check_row(direct_transfer[model], expected)

    temporal = {(row["population"], row["model"]): row for row in rows(root / "table-2-temporal.csv")}
    check_row(temporal["euro-pvi", "bilstm"], {"four_state": .0647, "binary": .0045})
    check_row(temporal["euro-pvi", "framewise"], {"four_state": .1207, "binary": .0175})
    modalities = {row["model"]: row for row in rows(root / "table-3-modalities.csv")}
    check_row(modalities["full"], {"euro_pvi_macro_f1": .6386})
    check_row(modalities["track-rgb"], {"four_state_error_at_60": .0714})
    if not args.euro_only:
        check_row(modalities["full"], {"road_validation_macro_f1": .7025})
        check_row(modalities["track-rgb"], {"road_validation_macro_f1": .7123})
    calibration = {(row["model"], row["budget"], row["label_set"]): row
                   for row in rows(root / "table-5-calibration.csv")}
    check_row(calibration["road-full-e11", "100", "binary"],
              {"assessment_coverage": .9335, "assessment_error": .0492})

    baselines = rows(root / "table-4-baselines.csv")
    for row, error in zip(baselines, (19.58, 12.09, 4.60), strict=True):
        result = float(row["error_pct"])
        if abs(result - error) > .005:
            raise SystemExit(f"{row['method']} error expected {error}%, got {result:.4f}%")

    projection = next(row for row in rows(root / "table-6-timing-projection.csv")
                      if row["tracks"] == "10000")
    check_row({"saved_fraction": float(projection["percent_saved"]) / 100}, {"saved_fraction": .4914})
    print("Euro-PVI results match." if args.euro_only else "Headline paper results match.")


if __name__ == "__main__":
    main()
