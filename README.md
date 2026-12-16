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

## Quick start on CPU

To verify the numbers above, you need [uv](https://docs.astral.sh/uv/), Git and **one 30 MB download**. The replay uses saved predictions and timing records. It requires no GPU, model weights or raw datasets.

Clone the repository once. If you already have a checkout, open a terminal in its root directory and run only the last two commands.

```bash
git clone https://github.com/yammooo/tracks-to-labels.git
cd tracks-to-labels
mkdir -p artifacts
uv sync --locked
```

[Obtain the replay bundle](DATA.md#paper-artifacts) and save it as `artifacts/paper-replay.tar.gz`. Then run the following commands from the repository root.

```bash
tar -xzf artifacts/paper-replay.tar.gz -C artifacts
uv run --locked python scripts/reproduce.py all \
  --inputs artifacts/paper-replay --output outputs/paper
uv run --locked python scripts/check-results.py outputs/paper
```

The check should print `Headline paper results match.` Open `outputs/paper/workload.csv` for the table above or `outputs/paper/figure-3.pdf` for the effect of adding labeled tracks. Use a new output directory for each experiment to keep results separate.

## Reproduce a specific result

For example, to compare input modalities in Table 2, run this after extracting the replay bundle.

```bash
uv run --locked python scripts/reproduce.py modalities \
  --inputs artifacts/paper-replay --output outputs/modalities
```

Open `outputs/modalities/table-2-modalities.csv`. To generate a different result, change the argument immediately after `scripts/reproduce.py` from `modalities` to a name below and choose a new `--output` directory.

| Argument | What it measures | Main output |
|---|---|---|
| `temporal` | Framewise vs. temporal classification | `table-1-temporal.csv` |
| `modalities` | Track features, RGB and 3D points | `table-2-modalities.csv` |
| `baselines` | ROAD, Qwen and the adapted Tsiakas rule | `table-3-baselines.csv` |
| `calibration` | Held-out performance of validation-selected cutoffs | `table-4-calibration.csv` |
| `timing` | Annotation times and projected savings | `table-5-timing.csv`, `table-5-timing-projection.csv` |
| `budgets` | Classifier fitting with 0 to 250 target tracks | `figure-3.pdf`, `budget-metrics.csv` and Table 4 |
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
