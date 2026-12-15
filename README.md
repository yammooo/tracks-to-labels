# From Tracks to Labels

Companion code for *From Tracks to Labels: Automatic Pedestrian Behavior Annotation Across Datasets*.

## Download trained models

The [v0.1.0 release](https://github.com/yammooo/tracks-to-labels/releases/tag/v0.1.0) contains the ROAD-Waymo, LOKI, and joint BiLSTM checkpoints used in the paper. Each includes its source normalization. Download the frozen encoders separately using the [pinned encoder instructions](DATA.md#road-checkpoint-inputs).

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

For the released weights, set `road_checkpoint` to `road-full-e11.pt` and pass the supplied `road-euro-pvi.toml`. For the original experiment archive, omit `--config`.

```bash
export PYTHONPATH="$PWD/src"
uv run --no-project --python "$gpu_python" python -u scripts/predict.py \
  --paths paths.toml --config /path/to/road-euro-pvi.toml --output outputs/road-zero-fit
```

For a smoke check, add `--sequences train/0067 train/0158 train/0339` and use a fresh output directory. Inference streams sequences from the native Euro-PVI package, encodes the RGB crops and LiDAR sweeps, and applies the original ROAD head and normalization to complete tracks. The full run writes four-state predictions and the zero-fit results for both label sets on the five paper folds.

## Extract all Euro-PVI embeddings

Set `road_checkpoint`, `loki_checkpoint`, and `joint_checkpoint` in `paths.toml` to the [three source checkpoints](DATA.md#head-fitting-inputs). The command encodes RGB and LiDAR once per sequence and uses each source checkpoint's own normalization. It saves the 128-D features and original logits for all three models.

For the released weights, pass `euro-pvi-extract.toml` from the release. For the original experiment archives, omit `--config`.

```bash
export PYTHONPATH="$PWD/src"
uv run --no-project --python "$gpu_python" python -u scripts/extract.py \
  --paths paths.toml --config /path/to/euro-pvi-extract.toml --output outputs/euro-pvi-extraction
```

Pass `outputs/euro-pvi-extraction/manifest.json` as `--features-manifest` to `scripts/adapt.py`. Use the same five-fold plan and saved budget subsets. A subset run with `--sequences` writes a partial bundle for inspection.

## Build source caches

Obtain the [native dataset inputs](DATA.md#native-source-preparation-inputs), including the verified frame mapping for ROAD. The companion invokes the paper's original preparation code from a pinned checkout. Set `[native]` and the four encoder paths in `paths.toml` using [the example](paths.example.toml).

```bash
git clone --no-checkout https://github.com/yammooo/pedestrian-behavior-labeling.git ../source-preparation-code
git -C ../source-preparation-code checkout --detach f35c0500e4a196ac49892509b51f7f53d9665178

uv run --locked --extra road-index python scripts/build-road-index.py \
  --road-root /path/to/road_waymo --waymo-root /path/to/waymo-v2.0.1 \
  --mapping-json /path/to/mapping.json --output outputs/native/road-index
```

LOKI can start directly with track preparation. `tracks` builds the 5 Hz collection, the paper's splits and training normalization, and the native box extension. Use `--source road-waymo` or `--source loki` to prepare one dataset.

```bash
uv run --locked --extra head-fit --extra road-index python scripts/build-source.py tracks \
  --source both --paths paths.toml --workspace outputs/native
```

Create the isolated Python 3.11 CUDA extractor environment from the pinned requirements, or set `gpu_python` to an [existing compatible Python](DATA.md#native-source-preparation-inputs).

```bash
uv venv --python 3.11 outputs/native/extractor-env
gpu_python="$PWD/outputs/native/extractor-env/bin/python"
uv pip install --python "$gpu_python" \
  -r ../source-preparation-code/experiments/E002a-feature-feasibility/requirements.txt
```

Run the bounded cache build first to check the native RGB/LiDAR inputs and estimate disk use. Full builds read the matching bounded manifest.

```bash
(
  set -e
  for source in road-waymo loki; do
    uv run --locked python scripts/build-source.py cache --source "$source" \
      --paths paths.toml --workspace outputs/native --python "$gpu_python" --scope bounded
    uv run --locked python scripts/build-source.py cache --source "$source" \
      --paths paths.toml --workspace outputs/native --python "$gpu_python" --scope full \
      --estimate "outputs/native/experiments/E005/${source}-cache-bounded/manifest.json"
  done
)
```

Set the four [training paths](DATA.md#source-training-inputs) for each source to the generated collection, setup, box extension, and full cache. All are under `outputs/native/experiments/`. For a bounded training check, point `cache` at the bounded directory and run the `train.py --smoke` command below. The bounded cache needs at least one group from each split.

On Aalto, six ROAD clips and two LOKI scenarios were rebuilt and used for one training update per source. Cached features matched the original arrays exactly on 21 sampled tracks. Full-size cache builds and full training runs remain unverified in this workflow.

## Train from prepared source data

Set the source paths in `paths.toml` using [the example](paths.example.toml) and the [source inputs](DATA.md#source-training-inputs). Use `--smoke` for one optimizer update and bounded validation. Omit it for a full training run.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$gpu_python" python -u scripts/train.py \
  --paths paths.toml --source road-waymo --output outputs/road-smoke --smoke
```

For a full cache, `uv run --locked python scripts/prepare.py --paths paths.toml --source road-waymo` verifies the manifests and split counts. Use `--source loki` or `--source joint` for the other training populations. Joint training balances ROAD and LOKI within every update and gives both validation sets equal weight. Single-source ablations use `--inputs track`, `track-rgb`, or `track-lidar`. Use `--temporal framewise` for the full-input framewise comparison. The trainer saves the earliest minimum-CE weights in `best-ce.pt`, plus `best.pt` for validation macro-F1 and `last.pt`. The paper selects `best-ce.pt` and uses validation macro-F1 for early stopping.

[Data and input layout](DATA.md)
