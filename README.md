# From Tracks to Labels

*Automatic Pedestrian Behavior Annotation Across Datasets*

Given a pedestrian track, the labeler uses the full timeline to predict behavior at each timestep. We use held-out validation tracks to set a confidence cutoff. A reviewer fills gaps and can correct prefilled labels. A track bypasses review when every timestep passes the cutoff.

![Overview of the pedestrian labeling and review workflow](docs/overview.svg)

The original ROAD-Waymo head produced the following results on the 1,000-track Euro-PVI benchmark with five-fold Learn then Test calibration.

| Task | Track-weighted timestep coverage | Error among accepted labels | Tracks bypassing review |
|---|---:|---:|---:|
| Binary crossing | 84.92% | 2.76% | 708 / 1,000 |
| Four-state behavior | 29.11% | 3.64% | 103 / 1,000 |

## Quick start on CPU

Get the 30 MB `paper-replay.tar.gz` from the [artifact page](DATA.md#paper-artifacts) and place it in `artifacts/`. Run from the repository root with [uv](https://docs.astral.sh/uv/).

```bash
tar -xzf artifacts/paper-replay.tar.gz -C artifacts
uv sync --locked
uv run --locked python scripts/reproduce.py all --inputs artifacts/paper-replay --output outputs/paper
uv run --locked python scripts/check-results.py outputs/paper
```

This regenerates the paper results from saved predictions and timing records. It needs no GPU, raw sensor data, or model weights. Choose an empty output directory.

## Reproduce a specific result

Use one of these names in place of `all`. CSV rates are fractions unless the column ends in `_pct`.

| Command | Output |
|---|---|
| `temporal` | `table-1-temporal.csv` |
| `modalities` | `table-2-modalities.csv` |
| `baselines` | `table-3-baselines.csv` from archived Qwen outputs and adapted-rule counts |
| `calibration` | `table-4-calibration.csv` |
| `timing` | `table-5-timing.csv` and `table-5-timing-projection.csv` |
| `budgets` | `figure-3.pdf`, `figure-3.png`, budget metrics and Table 4 |
| `workload` | `workload.csv`, `waiting-to-cross.csv`, and the LTT per-class table |
| `supplement` | Source transfer and 100-track per-class results under `supplement/` |

The baseline replay recomputes scores from saved results. It does not run Qwen inference or derive the adapted rule's road masks.

## Refit classifiers on CPU

Extract `embeddings.tar.gz`, the three checkpoint ZIPs, and `euro-pvi-protocol.tar.gz` into `artifacts/` as shown in the [artifact layout](DATA.md#paper-artifacts). This refits only the linear classifiers for the three source models on the saved fold subsets. It uses 200 additional labeled tracks per rotation for validation.

```bash
uv run --locked --extra head-fit python scripts/adapt.py \
  --features-manifest artifacts/embeddings/manifest.json \
  --fold-plan artifacts/euro-pvi-protocol/protocol/fold-plan.json \
  --budget-reference artifacts/euro-pvi-protocol/protocol \
  --output outputs/head-fits
```

The runner saves fitted weights, predictions, and metric tables in `outputs/head-fits/`. Use the CPU replay bundle for the full manuscript figure with the Qwen reference.
We verified that the archived embeddings reproduce the pooled budget and calibration tables after all 60 fits.

## Evaluate Euro-PVI

For inference, get [Euro-PVI, the paper protocol, and the two frozen encoders](DATA.md#euro-pvi-benchmark-inputs). Copy [paths.example.toml](paths.example.toml) to `paths.toml`, then fill in the dataset, encoder, and checkpoint paths. Set up the [CUDA environment](TRAINING.md#gpu-environment).

```bash
export PYTHONPATH="$PWD/src"
"$gpu_python" scripts/extract.py --paths paths.toml \
  --config artifacts/euro-pvi-extract.toml --output outputs/euro-pvi --fit-heads
```

This reads the official RGB and depth in place, runs the three published models and fits the target heads. For a small GPU check, use `--sequences train/0067 train/0158 train/0339` in place of `--fit-heads` and a fresh output directory.

We verified the official-data path against the prepared benchmark. Shared extraction matched across both layouts for all 1,000 tracks. Compared with the archived paper predictions, regenerating the encoder outputs changed pooled error at 60% coverage by at most 0.013 percentage points.

## Train and evaluate your own model

The [training guide](TRAINING.md) covers cache preparation, source training, and evaluating a newly trained checkpoint on the same Euro-PVI folds. The [model implementation](src/tracklabel/model.py) contains the three branches, spatial pooling, temporal model and classifier.

## Build source caches

The [source preparation instructions](TRAINING.md#prepare-the-source-datasets) list the ROAD-Waymo and LOKI inputs and build commands. [DATA.md](DATA.md) describes the native layouts and artifact access.
