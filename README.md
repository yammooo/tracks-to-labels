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

Use `tables` with the [additional prediction archives](DATA.md#additional-table-inputs) to regenerate the temporal, modality, external baseline, review workload, source transfer, and per-class coverage tables on CPU.

```bash
uv run --locked python scripts/reproduce.py tables --inputs /path/to/replay-bundle --output outputs/tables
```

Use `temporal`, `modalities`, `baselines`, `workload`, `source-transfer`, or `class-coverage` to run a single comparison. Metric columns ending in `_pct` are percentages. Other rate columns are fractions.

## Refit the Euro-PVI classifiers

Use the [frozen embedding and split artifacts](DATA.md#head-fitting-inputs) to run all 60 main CPU fits. Only the linear classifiers are optimized. Validation selects the earliest minimum-CE head per fold, with the original head eligible at update zero.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked --extra head-fit python -u scripts/adapt.py \
  --features-manifest /path/to/extraction/manifest.json \
  --fold-plan /path/to/protocol/fold-plan.json --budget-reference /path/to/protocol \
  --qwen-report /path/to/qwen-report.json --output outputs/head-fits
```

Each fit saves its weights, selection history, and validation and evaluation predictions. The runner also writes the original-head predictions and the ROAD–LOKI probability ensemble. With `--qwen-report`, `outputs/head-fits/replay/` contains the budget figure and empirical cutoff table.

## Run the ROAD checkpoint on Euro-PVI

Fill in `paths.toml` using [the example](paths.example.toml) and the [GPU dependencies](DATA.md#road-checkpoint-inputs). Set `gpu_python` to the Python executable in the GPU environment.

```bash
export PYTHONPATH="$PWD/src"
uv run --no-project --python "$gpu_python" python -u scripts/predict.py \
  --paths paths.toml --output outputs/road-zero-fit
```

For a smoke check, add `--sequences train/0067 train/0158 train/0339` and use a fresh output directory. Inference streams sequences from the native Euro-PVI package, encodes the RGB crops and LiDAR sweeps, and applies the original ROAD head and normalization to complete tracks. The full run writes four-state predictions and the zero-fit results for both label sets on the five paper folds.

## Extract all Euro-PVI embeddings

Set `road_checkpoint`, `loki_checkpoint`, and `joint_checkpoint` in `paths.toml` to the [three source checkpoints](DATA.md#head-fitting-inputs). The command encodes RGB and LiDAR once per sequence and uses each source checkpoint's own normalization. It saves the 128-D features and original logits for all three models.

```bash
export PYTHONPATH="$PWD/src"
uv run --no-project --python "$gpu_python" python -u scripts/extract.py \
  --paths paths.toml --output outputs/euro-pvi-extraction
```

Pass `outputs/euro-pvi-extraction/manifest.json` as `--features-manifest` to `scripts/adapt.py`. Use the same five-fold plan and saved budget subsets. A subset run with `--sequences` writes a partial bundle for inspection.

## Train from prepared source data

Set the source paths in `paths.toml` using [the example](paths.example.toml) and the [source inputs](DATA.md#source-training-inputs). Use `--smoke` for one optimizer update and bounded validation. Omit it for a full training run.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked python scripts/prepare.py --paths paths.toml --source road-waymo
uv run --no-project --python "$gpu_python" python -u scripts/train.py \
  --paths paths.toml --source road-waymo --output outputs/road-smoke --smoke
```

The preparation check verifies the frozen manifests and split counts without writing a cache. Use `--source loki` or `--source joint` for the other training populations. Joint training balances ROAD and LOKI within every update and gives both validation sets equal weight. Single-source ablations use `--inputs track`, `track-rgb`, or `track-lidar`. Use `--temporal framewise` for the full-input framewise comparison. The trainer saves the earliest minimum-CE weights in `best-ce.pt`, plus `best.pt` for validation macro-F1 and `last.pt`. The paper selects `best-ce.pt` and uses validation macro-F1 for early stopping.

[Data and input layout](DATA.md)
