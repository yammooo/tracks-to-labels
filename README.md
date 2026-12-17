# From Tracks to Labels

*Automatic Pedestrian Behavior Annotation Across Datasets*

Given a pedestrian track, the model uses past and future observations to label each timestep as **Moving**, **Stopped**, **Waiting to cross**, or **Crossing**. It combines motion and box measurements, camera images, and 3D points. For binary annotation, we combine the first three probabilities into **Not crossing**.

![From pedestrian tracks to automatically accepted labels and human review](docs/overview.svg)

On 1,000 Euro-PVI tracks, the ROAD-Waymo model gave the following results with its original classifier. We used labeled validation tracks to choose confidence cutoffs with Learn then Test (LTT). No Euro-PVI labels were used to fit this classifier.

| Task | Coverage | Error among accepted labels | Tracks bypassing review |
|---|---:|---:|---:|
| Binary crossing | 84.92% | 2.76% | 708 / 1,000 |
| Four-state behavior | 29.11% | 3.64% | 103 / 1,000 |

Coverage measures accepted timesteps, giving each track equal total weight. A track bypasses review only if **every** scored timestep is accepted.

**License.** [MIT](LICENSE) covers the original, independently licensable code. The trained ROAD-Waymo and joint models and their derivatives are released under the [Waymo non-commercial agreement](docs/waymo-license.html), including its restrictions on downstream use and modification. See [license scope and attribution](NOTICE.md) for all artifacts.

## Quick start on CPU

To verify the numbers above, you need [uv](https://docs.astral.sh/uv/), Git and **one 30 MB download**. The replay uses saved predictions and timing records. It requires no GPU, model weights or raw datasets.

Clone the repository once. If you already have a checkout, open a terminal in its root directory and run only the last two commands.

```bash
git clone --branch v0.1.0 https://github.com/yammooo/tracks-to-labels.git
cd tracks-to-labels
mkdir -p artifacts
uv sync --locked
```

Download and verify the [replay bundle](https://github.com/yammooo/tracks-to-labels/releases/tag/v0.1.0) from the repository root. These commands use curl and Linux checksum tools.

```bash
release=https://github.com/yammooo/tracks-to-labels/releases/download/v0.1.0
curl -fL "$release/paper-replay.tar.gz" -o artifacts/paper-replay.tar.gz
curl -fL "$release/SHA256SUMS" -o artifacts/SHA256SUMS
(cd artifacts && sha256sum --check --ignore-missing SHA256SUMS) &&
tar -xzf artifacts/paper-replay.tar.gz -C artifacts
uv run --locked python scripts/reproduce.py euro-pvi \
  --inputs artifacts/paper-replay --output outputs/euro-replay
uv run --locked python scripts/check-results.py --euro-only outputs/euro-replay
```

The check should print `Euro-PVI results match.` Open `outputs/euro-replay/workload.csv` for the table above or `outputs/euro-replay/figure-3.pdf` for the effect of adding labeled tracks. This run covers Tables 4–6 and the Euro-PVI results in Tables 1–3. Source validation cells stay blank in Tables 1 and 3, and Table 2 contains only Euro-PVI rows.

## Reproduce all six tables

The bundle includes ROAD-Waymo and LOKI predictions without their ground-truth labels. To include source validation, prepare the tracks from your own copies of both datasets. You can skip training, GPU inference and feature extraction.

1. [Configure the native paths](DATA.md#configure-data-paths) for [both datasets](DATA.md#native-source-preparation-inputs) and [build the ROAD index](TRAINING.md#1-set-the-source-and-input-paths). Skip the encoder setup.
2. Run the following commands. If you already built both track collections and splits, start at `restore-labels.py`.

```bash
uv run --locked --extra road-index python scripts/build-source.py tracks \
  --source both --paths paths.toml --workspace outputs/native
uv run --locked python scripts/restore-labels.py \
  --inputs artifacts/paper-replay --workspace outputs/native --output outputs/labeled-replay
uv run --locked python scripts/reproduce.py all \
  --inputs outputs/labeled-replay --output outputs/paper
uv run --locked python scripts/check-results.py outputs/paper
```

The check should print `Headline paper results match.` Keep the reconstructed labels local. Choose a new output directory for each run.

## Reproduce a specific result

For example, after reconstructing the labels, run this to reproduce Table 1.

```bash
uv run --locked python scripts/reproduce.py direct-transfer \
  --inputs outputs/labeled-replay --output outputs/direct-transfer
```

Open `outputs/direct-transfer/table-1-direct-transfer.csv`. Change the argument after `scripts/reproduce.py` to run a different analysis. For `baselines`, `calibration`, `timing`, `budgets`, `workload` and `class-coverage` you can use `--inputs artifacts/paper-replay` directly.

| Argument | What it measures | Main output |
|---|---|---|
| `direct-transfer` | Original classifiers evaluated on both source validation sets and Euro-PVI | `table-1-direct-transfer.csv` |
| `temporal` | Framewise vs. temporal classification | `table-2-temporal.csv` |
| `modalities` | Track features, RGB and 3D points | `table-3-modalities.csv` |
| `baselines` | ROAD, Qwen and the adapted Tsiakas rule | `table-4-baselines.csv` |
| `calibration` | Held-out performance of validation-selected cutoffs | `table-5-calibration.csv` |
| `timing` | Annotation times and projected savings | `table-6-timing.csv`, `table-6-timing-projection.csv` |
| `budgets` | Classifier fitting with 0 to 250 target tracks | `figure-3.pdf`, `budget-metrics.csv` and Table 5 |
| `workload` | Review workload and waiting-to-cross outcomes | `workload.csv`, `waiting-to-cross.csv`, `supplement/ltt-per-class.csv` |
| `supplement` | Source transfer and per-class scores after fitting on 100 tracks | `supplement/source-transfer.csv`, `supplement/road-e11-100-per-class.csv` |

The baseline comparison uses saved Qwen scores and per-fold counts from the adapted rule. Repeating VLM inference, generating road masks and running the human study are outside the replay.

## Refit classifiers on CPU

Choose this to repeat the learning experiment on Euro-PVI without extracting sensor features. [Download and unpack](DATA.md#paper-artifacts) the embeddings, Euro-PVI protocol and three model checkpoints. No raw datasets are needed.

```bash
uv run --locked --extra head-fit python scripts/adapt.py \
  --features-manifest artifacts/embeddings/manifest.json \
  --fold-plan artifacts/euro-pvi-protocol/protocol/fold-plan.json \
  --budget-reference artifacts/euro-pvi-protocol/protocol \
  --output outputs/head-fits
```

This fits the final linear classifier on 25, 50, 100 and 250 tracks for each of three models and five folds (60 fits). The zero-track result uses the original classifier. Each rotation reserves another 200 labeled tracks for validation and 200 for evaluation.

Read `outputs/head-fits/fits.json` for the fit records and `outputs/head-fits/replay/budget-metrics.csv` for pooled results. The quick start also includes the Qwen reference lines in Figure 3.

## Evaluate Euro-PVI

To run the three pretrained models on original camera and depth data, follow the [GPU evaluation walkthrough](TRAINING.md#evaluate-the-paper-models). Start with three sequences before running all 1,000 tracks. Euro-PVI is the only raw dataset required. The guide lists the necessary model files and encoders.

## Train and evaluate your own model

The [training guide](TRAINING.md#prepare-the-source-datasets) takes you from ROAD-Waymo or LOKI to trained weights and [evaluation on Euro-PVI](TRAINING.md#evaluate-a-new-checkpoint). To change the architecture, start with [MultimodalLabeler](src/tracklabel/model.py). The [training recipe](configs/source.toml) sets the optimizer and batch sizes.

## Reproducibility checks

All 60 CPU refits from the supplied embeddings reproduced the pooled fitting-budget and calibration tables exactly. Running the frozen encoders again on the official Euro-PVI data changed pooled error at 60% coverage by at most 0.013 percentage points compared with the saved paper predictions. See [source preparation checks](TRAINING.md#verification-scope) for the extent of training verification.
