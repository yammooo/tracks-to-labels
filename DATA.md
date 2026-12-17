# Data and model files

Choose one workflow. Each row lists everything you need to obtain for that step. A **checkpoint** contains learned model weights. An **embedding** is the vector the model passes to its final classifier.

| Goal | Files from the authors | Other downloads |
|---|---|---|
| Recompute Euro-PVI results and Figure 3 | Replay bundle | None |
| Include source validation in Tables 1–3 and the supplement | Replay bundle, frame mapping | ROAD-Waymo annotations, Waymo Perception, LOKI |
| Fit new classifiers on saved embeddings | Embeddings, protocol, three checkpoints | None |
| Run all three models on Euro-PVI | Protocol, three checkpoints, extraction settings | Euro-PVI, both frozen encoders |
| Train on ROAD-Waymo | Frame mapping | ROAD-Waymo annotations, Waymo Perception, both encoders |
| Train on LOKI | None | LOKI, both encoders |
| Evaluate your own full model | Protocol | Euro-PVI, both encoders |

## Paper artifacts

Use [release v0.1.0](https://github.com/yammooo/tracks-to-labels/releases/tag/v0.1.0) for the files below and `SHA256SUMS`. For the CPU quick start, download only `paper-replay.tar.gz` and `SHA256SUMS`. Keep each release together. Older fold plans, embeddings and source cache manifests may be incompatible.

| Bundle | Filename | Contents |
|---|---|---|
| Replay | `paper-replay.tar.gz` (30 MB) | Predictions, Euro-PVI reference labels and masks, rule counts and anonymized timing records. ROAD-Waymo and LOKI predictions include hashed track keys and offsets only alongside logits. |
| Embeddings | `embeddings.tar.gz` (22 MB) | 128-dimensional vectors and original classifier scores for all three models |
| Protocol | `euro-pvi-protocol.tar.gz` | Behavior labels, sensor alignment, five folds and fitting subsets |
| Checkpoints | `road-full-e11.zip`, `loki-full-e8.zip`, `joint-plain-e6.zip` (about 3 MB each) | ROAD, LOKI and joint weights with their training normalization statistics |
| Extraction settings | `euro-pvi-extract.toml` | Model settings and expected checkpoint checksums |
| Frame mapping | `road-waymo-mapping.tar.gz` | Hashed alignment keys for matching local ROAD and Waymo data |

**[Model and data terms](NOTICE.md).** The ROAD-Waymo and joint checkpoint archives include the [Waymo Dataset License Agreement for Non-Commercial Use](https://waymo.com/open/terms/#license-agreement) and attribution. Use and modification of those weights are subject to that agreement, including the non-commercial restrictions in Section 4. Obtain the raw datasets and frozen encoders separately under their respective terms.

From the repository root, run `mkdir -p artifacts`. Save the files for your workflow and the accompanying `SHA256SUMS` in that directory. On Linux, check the downloaded files and unpack them once with the following commands. The loops skip missing archives, so you can download a subset. Stop if a checksum fails.

```bash
(
  set -e
  cd artifacts
  sha256sum --check --ignore-missing SHA256SUMS
  for file in *.tar.gz; do
    if [ -f "$file" ]; then tar -xzf "$file"; fi
  done
  for file in *.zip; do
    if [ -f "$file" ]; then unzip -n "$file"; fi
  done
)
```

Check the entries for your workflow. Keep the filenames and directory structure so the scripts can find the checkpoints.

```text
artifacts/
  paper-replay/
  embeddings/manifest.json
  euro-pvi-protocol/protocol/fold-plan.json
  road-full-e11/road-full-e11.pt
  loki-full-e8/loki-full-e8.pt
  joint-plain-e6/joint-plain-e6.pt
  euro-pvi-extract.toml
  road-waymo-mapping/mapping.json
```

The [Euro-PVI replay](README.md#quick-start-on-cpu) and [classifier fitting](README.md#refit-classifiers-on-cpu) work without a paths file.

## Configure data paths

To prepare source tracks or run GPU workflows, copy [paths.example.toml](paths.example.toml) to `paths.toml` once. Edit only the entries needed for your workflow. Paths are absolute or relative to the directory holding `paths.toml`. Keep top-level entries above the first bracketed section. The template already points to the extracted paper files and the default training outputs.

## Euro-PVI benchmark inputs

Request [Euro-PVI from its provider](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/euro-pvi-dataset/request-access-to-euro-pvi-dataset). Set `euro_pvi` to the directory containing **both** `traj_data` and `raw_data`. For example, if you set `euro_pvi = "/data/Euro_PVI"`, the loader expects the following layout.

```text
/data/Euro_PVI/
  traj_data/train.json
  raw_data/seq_train/
    0067/images/
    0067/depth/
    ...
```

Keep `euro_pvi_protocol = "artifacts/euro-pvi-protocol"`. The loader uses `reference-labels.csv` to match annotations and boxes by split, sequence, pedestrian ID and frame. It matches the hashed keys in `camera-frames.csv` to local WebP and EXR filename stems and reads sensor availability and fitted camera yaw from the same CSV. The loader selects the 1,000 benchmark tracks automatically. Leave the original images, depth files and trajectories in place.

## Frozen encoders

The image encoder (DINOv3) and point-cloud encoder (Tiny-Utonia) stay fixed during training. You need their code and weights to create sensor features or run inference from raw data. You can skip these downloads when training from a completed feature cache.

From the repository root, clone the two source trees at the revisions used for the paper. Keep them unmodified because the loader verifies the Git revisions and weight files.

```bash
mkdir -p artifacts/encoders
git clone https://github.com/facebookresearch/dinov3.git artifacts/encoders/dinov3
git -C artifacts/encoders/dinov3 checkout --detach 6876159a11b4df116f30f667f8c9888617df0751
git clone https://github.com/Pointcept/Utonia.git artifacts/encoders/Utonia
git -C artifacts/encoders/Utonia checkout --detach de1f9deef4ee65e508d74347f8d0eb848d878abb
```

1. Request the **ViT-B/16 LVD-1689M** checkpoint from [DINOv3](https://github.com/facebookresearch/dinov3#pretrained-models). Save `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` in `artifacts/encoders/`.
2. Download `utonia_tiny.pth` from the [pinned Utonia revision](https://huggingface.co/Pointcept/Utonia/tree/9457f025e36c7001ee962a542f0d27a5b600e1e7) into the same directory.

The defaults for `dino_code`, `dino_weights`, `utonia_code` and `tiny_weights` match these locations. If you already have the files elsewhere, point those four entries at your copies.

## Native source preparation inputs

For single-source training, download only the dataset you plan to use. For joint training, prepare both separately. The following examples assume you keep raw datasets under `/data`. Substitute your own locations in the commands and in the `[native]` section of `paths.toml`.

### ROAD-Waymo

Download the [ROAD-Waymo annotations](https://github.com/salmank255/Road-waymo-dataset) and [Waymo Perception v2.0.1](https://waymo.com/open/download/). Keep the ROAD JSON and the Waymo training components in separate directories.

```text
/data/road_waymo/road_waymo_trainval_v1.0.json
/data/waymo-v2.0.1/training/
  camera_image/
  camera_box/
  camera_calibration/
  vehicle_pose/
  lidar/
  lidar_pose/
  lidar_calibration/
  lidar_box/
  camera_to_lidar_box_association/
```

Each component directory must contain the matching segment Parquet files. Set `waymo_root = "/data/waymo-v2.0.1"`, one level above `training/`. Leave `road_index` at its default. The [index command](TRAINING.md#prepare-the-source-datasets) takes the ROAD directory separately and uses the frame mapping to align all 798 annotated clips with Waymo timestamps.

### LOKI

Obtain the 644-scenario [LOKI dataset](https://usa.honda-ri.com/loki). Set `loki_root` to the directory containing the scenario folders. Each scenario must contain the following files directly.

```text
/data/loki_data/scenario_*/
  image_*.png
  label2d_*.json
  label3d_*.txt
  pc_*.ply
  odom_*.txt
```

## Source training inputs

[Source preparation](TRAINING.md#prepare-the-source-datasets) writes four sets of files per dataset. Keep the defaults under `[road-waymo]` and `[loki]` if you use `outputs/native`. If you move a prepared dataset, update all four paths together.

| Key | What the trainer reads |
|---|---|
| `collection` | 5 Hz tracks and native annotations in `tracks/*.npz`, indexed by `manifest.json` |
| `setup` | `setup.json` with grouped splits and training-set normalization |
| `bbox` | Aligned 2D box features and their manifest |
| `cache` | RGB and 3D feature arrays, scene indices, `manifest.json` and `tracks.json` |

The paper uses 4,380 training and 1,110 validation tracks grouped by ROAD clip, and 8,574 training and 1,861 validation tracks grouped by LOKI scenario.
