# Training and GPU evaluation

## GPU environment

Use Linux x86-64, Python 3.11 and a CUDA 12.6-compatible NVIDIA driver. The frozen encoders use the pinned PyTorch, FlashAttention and sparse-convolution builds listed in [requirements-gpu.txt](requirements-gpu.txt).

```bash
uv venv --python 3.11 outputs/gpu-env
export gpu_python="$PWD/outputs/gpu-env/bin/python"
uv pip install --python "$gpu_python" -r requirements-gpu.txt
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

Get the upstream [encoder code and weights](DATA.md#frozen-encoders). Copy [paths.example.toml](paths.example.toml) to `paths.toml` and fill in the paths. The CPU replay uses its own locked environment and does not need these packages.

## Train a model

Use the [prepared source inputs](DATA.md#source-training-inputs), or build them below.

```bash
"$gpu_python" scripts/train.py --paths paths.toml --source road-waymo \
  --output outputs/road-model
```

Use `--smoke` with a fresh output directory for one optimizer update and bounded validation. Choose `--source loki` or `--source joint` for the other training populations. Joint training balances the two sources within each update and gives both validation sets equal weight. On a single source, use `--inputs track`, `track-rgb` or `track-lidar` for a sensor ablation. Use `--temporal framewise` for the framewise comparison.

Training saves `best-ce.pt` and `best.pt` for source validation cross-entropy and macro-F1, plus `last.pt`. The paper selects the earliest minimum-CE checkpoint and uses validation macro-F1 for early stopping. The model accepts its original source normalization at inference.

To experiment with a different batch size or input and temporal combination, copy [configs/source.toml](configs/source.toml), edit it, and pass `--config /path/to/recipe.toml --custom` to `scripts/train.py`.

## Evaluate a new checkpoint

Set the Euro-PVI inputs in `paths.toml` as described in [DATA.md](DATA.md#euro-pvi-benchmark-inputs).

```bash
"$gpu_python" scripts/predict.py --paths paths.toml \
  --checkpoint outputs/road-model/best-ce.pt --output outputs/road-predictions

uv run --locked python scripts/evaluate.py \
  --predictions outputs/road-predictions/predictions.npz \
  --fold-plan artifacts/euro-pvi-protocol/protocol/fold-plan.json \
  --output outputs/road-evaluation
```

The first command reads the architecture and normalization from the checkpoint. The second reports matched coverage, empirical cutoffs, and Learn then Test on CPU, using 200 labeled validation tracks per rotation for cutoffs. The [published model workflow](README.md#evaluate-euro-pvi) additionally checks the published checkpoint hashes and epochs.

## Prepare the source datasets

Obtain the [native source inputs](DATA.md#native-source-preparation-inputs), including the frame mapping for ROAD. Set the dataset roots and four encoder paths in `paths.toml`.

For ROAD, build the index once.

```bash
uv run --locked --extra road-index python scripts/build-road-index.py \
  --road-root /path/to/road_waymo --waymo-root /path/to/waymo-v2.0.1 \
  --mapping-json artifacts/road-waymo-mapping/mapping.json --output outputs/native/road-index
```

LOKI starts directly with track preparation. This constructs 5 Hz tracks, splits, normalization statistics, and box features.

```bash
uv run --locked --extra road-index python scripts/build-source.py tracks \
  --source both --paths paths.toml --workspace outputs/native
```

The bounded feature build checks data and estimates storage. The full feature build uses that estimate. On the paper hardware, the full RGB and LiDAR array payloads were about 288 GB for ROAD and 225 GB for LOKI. Keep the native data separately.

```bash
for source in road-waymo loki; do
  uv run --locked python scripts/build-source.py cache --source "$source" \
    --paths paths.toml --workspace outputs/native --python "$gpu_python" --scope bounded &&
  uv run --locked python scripts/build-source.py cache --source "$source" \
    --paths paths.toml --workspace outputs/native --python "$gpu_python" --scope full || break
done
```

Use the four paths in each source table in `paths.toml` to point training at the generated collection, setup, boxes, and cache. For a bounded training check, use a cache covering at least one group per split. For full caches, `uv run --locked python scripts/prepare.py --paths paths.toml --source road-waymo` checks the manifests and population sizes.

## Verification scope

We rebuilt both source populations and checked the splits, labels, track and box features, and normalization against the paper inputs. On six ROAD clips and two LOKI scenarios, we compared 21 tracks with the archived caches. All sampled RGB and LiDAR features matched exactly. Each source passed one GPU optimizer update and bounded validation on an RTX 4080 laptop. These checks cover the data path and training loop. We have not repeated full source training in this checkout.
