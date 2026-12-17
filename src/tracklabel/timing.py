"""Recompute the binary annotation timing table from per-track counts."""

import csv
import json
from pathlib import Path


COUNTS = ("tn", "fp", "fn", "tp")
PROJECTION_SIZES = (1_000, 5_000, 10_000)


def read_tracks(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["active_seconds"] = float(row["active_seconds"])
        row.update({name: int(row[name]) for name in COUNTS})
    return rows


def summarize(tracks):
    masses = {name: 0.0 for name in COUNTS}
    for track in tracks:
        labeled = sum(track[name] for name in COUNTS)
        if labeled <= 0:
            raise ValueError("Every timed track must have at least one scored label")
        for name in COUNTS:
            masses[name] += track[name] / labeled
    tp, fp, fn = (masses[name] for name in ("tp", "fp", "fn"))
    return {
        "tracks": len(tracks),
        "seconds_per_track": sum(row["active_seconds"] for row in tracks) / len(tracks),
        "reference_disagreement": (fp + fn) / sum(masses.values()),
        "crossing_precision": tp / (tp + fp) if tp + fp else None,
        "crossing_recall": tp / (tp + fn) if tp + fn else None,
    }


def timing_results(tracks, workload):
    manual = [row for row in tracks if row["arm"] == "manual"]
    assisted = [row for row in tracks if row["arm"] == "assisted"]
    strata = {
        "manual-would-skip": [row for row in manual if row["review_status"] == "skip"],
        "manual-flagged": [row for row in manual if row["review_status"] in ("partial", "blank")],
        "assisted-flagged": [row for row in assisted if row["review_status"] in ("partial", "blank")],
    }
    if [len(rows) for rows in strata.values()] != [25, 25, 50] or len(tracks) != 100:
        raise ValueError("Expected the 100 timed tracks with group sizes 25, 25, and 50")
    observed = {name: summarize(rows) for name, rows in strata.items()}
    reviewed = {
        status: summarize([row for row in assisted if row["review_status"] == status])
        for status in ("partial", "blank")
    }
    skip, partial, blank = (workload[name] for name in ("skip_tracks", "partial_tracks", "blank_tracks"))
    total = skip + partial + blank
    calibration_tracks = workload["calibration_tracks"]

    def rates(metric):
        manual_rate = (
            skip * observed["manual-would-skip"][metric]
            + (partial + blank) * observed["manual-flagged"][metric]
        ) / total
        assisted_rate = (partial * reviewed["partial"][metric] + blank * reviewed["blank"][metric]) / total
        return manual_rate, assisted_rate

    manual_seconds, assisted_seconds = rates("seconds_per_track")
    manual_error, assisted_error = rates("reference_disagreement")
    assisted_error += (skip / total) * workload["skip_error"]
    projections = []
    for size in PROJECTION_SIZES:
        manual_hours = size * manual_seconds / 3600
        assisted_hours = (calibration_tracks * manual_seconds + (size - calibration_tracks) * assisted_seconds) / 3600
        projections.append({
            "tracks": size,
            "manual_hours": manual_hours,
            "assisted_hours": assisted_hours,
            "hours_saved": manual_hours - assisted_hours,
            "percent_saved": 100 * (1 - assisted_hours / manual_hours),
        })
    return {
        "observed": observed,
        "workload": workload,
        "manual_seconds_per_track": manual_seconds,
        "assisted_seconds_per_track_after_calibration": assisted_seconds,
        "manual_reference_disagreement": manual_error,
        "assisted_reference_disagreement_after_calibration": assisted_error,
        "projections": projections,
    }


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay_timing(input_dir: Path, output_dir: Path):
    tracks = read_tracks(input_dir / "timing-tracks.csv")
    workload = json.loads((input_dir / "timing-workload.json").read_text())
    report = timing_results(tracks, workload)
    (output_dir / "timing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_rows(output_dir / "table-6-timing.csv", [
        {"condition": name, **stats} for name, stats in report["observed"].items()
    ])
    write_rows(output_dir / "table-6-timing-projection.csv", report["projections"])
