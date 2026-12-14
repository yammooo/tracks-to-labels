# From Tracks to Labels

Companion code for *From Tracks to Labels: Automatic Pedestrian Behavior Annotation Across Datasets*.

## Replay saved results on CPU

The CPU replay regenerates the Euro-PVI fitting-budget figure, empirical cutoff table, and binary annotation timing table from saved evaluation inputs.

```bash
uv sync --locked
uv run --locked python scripts/reproduce.py all --inputs /path/to/replay-bundle --output outputs/replay
```

Choose an empty output directory. Use `budgets` or `timing` in place of `all` to run one part. The evaluation uses equal track weights, ranks predictions separately in each evaluation fold for the 60% comparison, and estimates empirical cutoffs on the corresponding validation folds.

The replay writes `figure-2.pdf`, `budget-metrics.csv`, `cutoff-metrics.csv`, `timing-observed.csv`, and `timing-projection.csv` alongside the fold metrics and unrounded JSON results.

## Run the ROAD checkpoint on Euro-PVI

Fill in `paths.toml` using [the example](paths.example.toml) and the [GPU dependencies](DATA.md#road-checkpoint-inputs). Set `gpu_python` to the Python executable in the GPU environment.

```bash
export PYTHONPATH="$PWD/src"
uv run --no-project --python "$gpu_python" python -u scripts/predict.py \
  --paths paths.toml --output outputs/road-zero-fit
```

For a smoke check, add `--sequences train/0067 train/0158 train/0339` and use a fresh output directory. Inference streams sequences from the native Euro-PVI package, encodes the RGB crops and LiDAR sweeps, and applies the original ROAD head and normalization to complete tracks. The full run writes four-state predictions and the zero-fit results for both label sets on the five paper folds.

[Data and input layout](DATA.md)
