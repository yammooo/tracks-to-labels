# GPU evaluation and training

Run these commands in Bash from the repository root. Start with the environment setup, then choose a workflow.

- [Evaluate the three paper models](#evaluate-the-paper-models) on Euro-PVI.
- [Build training inputs](#prepare-the-source-datasets) from ROAD-Waymo or LOKI.
- [Train a model](#train-a-model) with completed training inputs.
- [Evaluate your checkpoint](#evaluate-a-new-checkpoint) on the same Euro-PVI tracks.

If you only want the tables and figures, use the [CPU quick start](README.md#quick-start-on-cpu).

## GPU environment

Use Git, [uv](https://docs.astral.sh/uv/), Linux x86-64 and an NVIDIA driver compatible with CUDA 12.6. Check that `nvidia-smi` shows your GPU. We used a 12 GB RTX 4080 laptop GPU.

**Once per checkout**, create a separate Python 3.11 environment for the GPU dependencies. The CPU commands use the project's locked environment automatically.

```bash
mkdir -p outputs artifacts
cp -n paths.example.toml paths.toml
uv venv --python 3.11 outputs/gpu-env
uv pip install --python outputs/gpu-env/bin/python -r requirements-gpu.txt
uv pip check --python outputs/gpu-env/bin/python
```

**In each new terminal**, change to the repository root and run this block before any GPU command.

```bash
export gpu_python="$PWD/outputs/gpu-env/bin/python"
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$gpu_python" -c 'import torch; print(torch.cuda.get_device_name())'
```

Edit [the local paths file](DATA.md#configure-data-paths) for the workflow you choose. Examples below use separate output directories. For a second run, choose a new directory and use it in the following commands too.

## Evaluate the paper models

Download and extract the [three checkpoint ZIPs, Euro-PVI protocol and extraction settings](DATA.md#paper-artifacts). Obtain [Euro-PVI](DATA.md#euro-pvi-benchmark-inputs) and [both encoders](DATA.md#frozen-encoders). Set `euro_pvi` in `paths.toml` and check the remaining top-level paths. No source training data is needed.

First, check that the models can read three sequences.

```bash
"$gpu_python" scripts/extract.py --paths paths.toml \
  --config artifacts/euro-pvi-extract.toml --output outputs/euro-check \
  --sequences train/0067 train/0158 train/0339
cat outputs/euro-check/summary.json
```

Expect `partial` with three sequences and five tracks per model. The check processes only the listed sequences.

For the full benchmark, run the three models together so they share the encoder work. The following command also refits the final classifiers at the paper's training budgets.

```bash
"$gpu_python" scripts/extract.py --paths paths.toml \
  --config artifacts/euro-pvi-extract.toml --output outputs/euro-pvi --fit-heads
```

Check `outputs/euro-pvi/summary.json` for `complete` and 1,000 tracks per model. The extracted features are indexed by `manifest.json`. Read `outputs/euro-pvi/head-fits/replay/budget-metrics.csv` for the scores. Omit `--fit-heads` if you only want the original model outputs.

## Prepare the source datasets

Choose one source at a time. This step converts raw recordings to tracks, then runs the frozen encoders once to save features for training. If you have already built [all four training inputs](DATA.md#source-training-inputs), go directly to [training](#train-a-model).

### 1. Set the source and input paths

Obtain [both encoder checkouts and weights](DATA.md#frozen-encoders). Set the four encoder paths at the top of `paths.toml`. Then follow **one** of the two options below.

**ROAD-Waymo.** Get the [ROAD and Waymo files](DATA.md#road-waymo) and [frame mapping](DATA.md#paper-artifacts). Set `[native].waymo_root` in `paths.toml`. Replace the two example directories below with your actual dataset roots. Use the same Waymo root in both places. Build the index once.

```bash
source_name=road-waymo
uv run --locked --extra road-index python scripts/build-road-index.py \
  --road-root /data/road_waymo --waymo-root /data/waymo-v2.0.1 \
  --mapping-json artifacts/road-waymo-mapping/mapping.json \
  --output outputs/native/road-index
```

**LOKI.** Get the [LOKI scenarios](DATA.md#loki) and set `[native].loki_root` in `paths.toml`. LOKI needs no ROAD index.

```bash
source_name=loki
```

### 2. Build the tracks and estimate disk space

In the same terminal, run the following for the selected source. The first command prepares 5 Hz tracks, splits, normalization statistics and 2D box features. The second runs the encoders on a small sample of recordings.

```bash
uv run --locked --extra road-index python scripts/build-source.py tracks \
  --source "$source_name" --paths paths.toml --workspace outputs/native
uv run --locked python scripts/build-source.py cache --source "$source_name" \
  --paths paths.toml --workspace outputs/native --python "$gpu_python" --scope bounded
"$gpu_python" -c 'import json, sys; print(round(json.load(open(sys.argv[1]))["projection"]["projected_total_bytes"] / 1e9, 1), "GB estimated")' \
  "outputs/native/features/$source_name-bounded/manifest.json"
df -h outputs/native
```

The paper feature arrays occupied about **288 GB for ROAD-Waymo** and **225 GB for LOKI**, in addition to the raw data. Allow at least 20 GB of free space beyond the estimate. Keep the bounded directory for the next command.

### 3. Extract the full features and verify the split

```bash
uv run --locked python scripts/build-source.py cache --source "$source_name" \
  --paths paths.toml --workspace outputs/native --python "$gpu_python" --scope full
"$gpu_python" scripts/prepare.py --paths paths.toml --source "$source_name"
```

Look for `ready` and the [expected track counts](DATA.md#source-training-inputs). The complete feature cache is under `outputs/native/features/` in a directory ending in `-full`. To train jointly, repeat steps 1–3 for the other source.

## Train a model

Training reads the completed features from the source section of `paths.toml`. The two large encoders stay frozen. The model learns how to pool the features, combine the modalities and label the timeline.

Check one optimizer update and a short validation pass first. Then run full training in a separate directory.

```bash
"$gpu_python" scripts/train.py --paths paths.toml --source road-waymo \
  --smoke --output outputs/road-check
"$gpu_python" scripts/train.py --paths paths.toml --source road-waymo \
  --output outputs/road-model
```

For LOKI, use `--source loki`. For balanced joint training, use `--source joint` with both datasets prepared. Change the output paths accordingly.

| Experiment | Arguments to add to the training command |
|---|---|
| Full multimodal BiLSTM | None (default) |
| Track features only, one source | `--inputs track` |
| Track features and RGB, one source | `--inputs track-rgb` |
| Track features and 3D points, one source | `--inputs track-lidar` |
| Framewise MLP with all modalities, one source | `--temporal framewise` |

Read `history.json` in the run directory for epoch metrics. The paper uses **`best-ce.pt`**, the earliest checkpoint with minimum validation cross-entropy. Joint training weights the two validation sets equally. Validation macro-F1 controls early stopping and selects `best.pt`. The last epoch is saved in `last.pt`.

For a different batch size, copy [configs/source.toml](configs/source.toml) to `outputs/my-recipe.toml`, edit `batch_tracks` and add `--config outputs/my-recipe.toml --custom` to the training command. Joint batches must have an even number of tracks.

## Evaluate a new checkpoint

Use a checkpoint produced by `scripts/train.py`. Get the [Euro-PVI protocol](DATA.md#paper-artifacts), [raw Euro-PVI data](DATA.md#euro-pvi-benchmark-inputs) and the [encoders](DATA.md#frozen-encoders) used by your model. Verify the top-level paths in `paths.toml`. You do not need the paper's checkpoint ZIPs.

```bash
"$gpu_python" scripts/predict.py --paths paths.toml \
  --checkpoint outputs/road-model/best-ce.pt --output outputs/road-predictions

uv run --locked python scripts/evaluate.py \
  --predictions outputs/road-predictions/predictions.npz \
  --fold-plan artifacts/euro-pvi-protocol/protocol/fold-plan.json \
  --output outputs/road-evaluation
```

Prediction uses the architecture and normalization stored in your checkpoint. Evaluation keeps the classifier fixed and uses 200 validation tracks per fold to select confidence cutoffs. In `outputs/road-evaluation/`, open `metrics.csv` for matched coverage and empirical calibration, and `ltt.csv` for Learn then Test results.

## Verification scope

We rebuilt both source populations and checked the splits, labels, track and box features, and normalization against the paper inputs. For 21 tracks across six ROAD clips and two LOKI scenarios, the RGB and LiDAR features matched those used in the paper exactly. We also ran one optimizer update and validation on a small subset of each dataset on an RTX 4080 laptop GPU. These checks cover data preparation and the training loop. We have not repeated full source training with this code.
