# Data and replay inputs

## Euro-PVI benchmark inputs

Download the original Euro-PVI release through the provider's [access form](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/euro-pvi-dataset/request-access-to-euro-pvi-dataset). Set `euro_pvi` to the extracted `Euro_PVI/` root with `traj_data/train.json` and `raw_data/seq_train/<sequence>/{images,depth}/`. The reader uses WebP images and camera-registered OpenEXR depth in place.

Set `euro_pvi_protocol` to the extracted paper label bundle. `reference-labels.csv` contains the author-assigned behavior states and tracked box annotations keyed by `(split, seq, inst_id, frame)`. `camera-frames.csv` identifies the matching RGB and depth files by timestamp, records sensor availability, and supplies the fitted camera yaw used by the paper. The reader gets camera and world positions directly from `traj_data/train.json`. `protocol/fold-plan.json` and the per-fold subset files define the paper's evaluation. See [the pinned encoder inputs](#road-checkpoint-inputs).

The legacy internal layout is also supported. Set `euro_pvi` to `ped_intention_1000/`, omit `euro_pvi_protocol`, and supply `fold_plan` explicitly. Its prepared sensor paths are resolved relative to that root.

## CPU replay bundle

Keep the bundle outside Git and point `--inputs` to its root. The budget replay uses the saved validation and evaluation predictions for each model, fold, and target training budget. It runs without a GPU, pretrained encoder weights, or sensor caches.

```text
replay-bundle/
  euro-pvi/
    <model>/fold-00/budget-0000-draw-00/
      development-predictions.npz
      assessment-predictions.npz
  timing-tracks.csv
  timing-workload.json
```

- Model directories are `road-full-e11`, `loki-full-e8`, `joint-plain-e6`, and `road-loki-mean`. Include folds 00–04 with matching draw indices and budgets 0000, 0025, 0050, 0100, and 0250. Each NPZ contains `logits`, `targets`, and `gt_valid` on a shared grid. The `offsets` array marks each track's span and `metadata` is a JSON list with its `locator` and timestamp `group`.
- `timing-tracks.csv` contains one row per timed track with `arm,review_status,active_seconds,tn,fp,fn,tp`. The four counts compare the submitted binary labels with the reference at scored timesteps. `timing-workload.json` gives the full-population `skip_tracks`, `partial_tracks`, `blank_tracks`, and `skip_error`, plus `calibration_tracks`.

Access to per-track evaluation artifacts is subject to the dataset and annotation release terms. The repository contains the replay code.

## Additional table inputs

The `tables` command extends the replay bundle above with these files in the same prediction archive format. The ROAD full-modality rows and review workload reuse the existing `road-full-e11` archives.

| Path within the replay bundle | Contents |
|---|---|
| `source/modalities/{road-waymo,loki}/{track,track-rgb,track-lidar,full}.npz` | Minimum-CE source-validation predictions for the four input arms. |
| `source/transfer/<training-source>/<validation-source>.npz` | ROAD-Waymo on LOKI, LOKI on ROAD-Waymo, and plain joint on both sources, from the original heads with source normalization. The same-source controls reuse `source/modalities/<source>/full.npz`. |
| `source/temporal/{road-waymo,loki}/framewise.npz` | Framewise MLP predictions on the same source validation populations. |
| `euro-pvi/temporal/road/framewise/fold-XX/assessment-predictions.npz` | Zero-fit ROAD framewise MLP predictions on the five held-out folds. |
| `euro-pvi/modalities/track-only/predictions.npz` | The 1,000 out-of-fold track-only predictions before fitting. |
| `euro-pvi/modalities/{track-rgb,track-lidar,learned-fusion}/fold-XX/budget-NNNN-draw-XX/` | Development and assessment predictions for budgets 0000 and 0100 for the two single-sensor arms and 0100 for learned fusion. Equal averaging is computed from the two sensor arms. |

Use the directory names `road-waymo`, `loki`, and `joint` for the training sources. The per-class table reuses the `road-full-e11` 100-track prediction pairs from the budget replay.

## Head-fitting inputs

Supply the Euro-PVI extraction `manifest.json` with the three paper keys `road-full-e11`, `loki-full-e8`, and `joint-plain-e6`. Each entry points to its original source checkpoint and three pickle-free embedding archives. The archives store aligned 128-D post-normalization features, original logits, reference labels, valid slots, and track and recording IDs. Keep the archives produced by the frozen model with the same checkpoint and source normalization. The three historical archive partitions together contain all 1,000 tracks. The fit, validation, and evaluation sets for each rotation come from the five-fold plan.

To regenerate these archives, run `scripts/extract.py` with the same native Euro-PVI package and encoders as ROAD inference. The [extraction config](configs/euro-pvi-extract.toml) pins the original checkpoint checksums and readout profiles. New archives use the first rotation's 600/200/200 grouping for storage. The fitter reads all three files and constructs every rotation from the supplied plan. Keep checkpoint paths resolvable relative to the generated manifest.

The protocol directory contains `fold-plan.json` with the 100-track subsets, and `fold-00/subset-plans.json` through `fold-04/subset-plans.json` with the nested 25-, 50-, and 250-track subsets. Each rotation uses 200 additional labeled development tracks for checkpoint selection and cutoff calibration. Fit runs use CPU PyTorch. The frozen RGB and LiDAR encoders are only needed when generating embeddings.

## ROAD checkpoint inputs

Use the [Euro-PVI benchmark inputs](#euro-pvi-benchmark-inputs) and the original ROAD epoch-11 checkpoint with its stored normalization. The release's inference config pins the distributed checkpoint hash, fold-plan hash, and readout profile. The configs in the checkout pin the original experiment archive files.

The frozen encoders run in a separate CUDA environment. The verified Aalto environment uses Python 3.11, PyTorch 2.7.1 + CUDA 12.6, torchvision 0.22.1, NumPy 2.4.6, Pillow 12.3.0, FlashAttention 2.7.4.post1, `spconv-cu126` 2.3.8, and `torch-scatter` 2.1.2 built for PyTorch 2.7 and CUDA 12.6. Use the pinned upstream encoder code and dependencies with the official DINOv3 ViT-B/16 LVD-1689M `.pth` and Tiny-Utonia weights.

| Encoder | Pinned code and weights |
|---|---|
| DINOv3 ViT-B/16 | Code revision [6876159](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751) and the official `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`. |
| Tiny-Utonia | Code revision [de1f9de](https://github.com/Pointcept/Utonia/tree/de1f9deef4ee65e508d74347f8d0eb848d878abb) and the `utonia_tiny.pth` [weight revision 9457f02](https://huggingface.co/Pointcept/Utonia/tree/9457f025e36c7001ee962a542f0d27a5b600e1e7). |

## Source training inputs

Each source uses four paths. The original source preparation records refer to them by experiment number.

| Key | Expected path and contents |
|---|---|
| `collection` | E001 prepared tracks at `reader-preparation/<source>/`. Contains `manifest.json` and `tracks/*.npz` with kinematics and native annotations on the 5 Hz grid. |
| `setup` | E001 `data-setup/<source>/setup.json` with frozen grouped splits, train normalization, and verified annotation overrides. |
| `bbox` | E001b `bbox-native/<source>/` with its manifest and aligned native 2D-box tracks. |
| `cache` | Complete E005 spatial cache with `manifest.json`, `tracks.json`, `scenes/`, and `arrays/`. The reader uses memory mapping and keeps the original per-token inside-3D-box flag on source data. |

Use the prepared train/validation populations of 4,380/1,110 ROAD tracks and 8,574/1,861 LOKI tracks. The [training recipe](configs/source.toml) fixes the optimizer, warmup, stopping, and microbatch profiles. On Aalto the original spatial array payloads were about 288 GB for ROAD and 225 GB for LOKI, excluding native data. The companion reads these caches in place. See [the build commands](README.md#build-source-caches) to regenerate them.

## Native source preparation inputs

- **ROAD-Waymo.** Use `road_waymo_trainval_v1.0.json` and Waymo Perception v2.0.1. In Waymo's `training/`, keep matching segment Parquet files under `camera_image`, `camera_box`, `camera_calibration`, `vehicle_pose`, `lidar`, `lidar_pose`, `lidar_calibration`, `lidar_box` and `camera_to_lidar_box_association`.
- **ROAD frame mapping.** The index builder requires the verified ROAD clip/frame to Waymo segment/timestamp mapping, `final_color/mapping.json` (SHA-256 `941eb0c3b28b7ecde2656020c143b4b4eb00f1e01ec241be7feba80ccce906b6`). It uses the 798 annotated clips. ROAD clip and frame IDs do not identify their Waymo timestamps on their own. The mapping is a small, separate artifact whose access must be arranged. The builder uses the published camera-to-LiDAR association for the matched object IDs.
- **LOKI.** Use the 644-scenario layout listed below. Supply the entire release to reconstruct the grouped population. The pinned source preparation revision contains the nominal time grid, transform, split rules, and label mappings.
- **Encoder environment.** Use the pinned [encoder code and weights](#road-checkpoint-inputs) and GPU environment. The verified source build also used PyArrow 25.0.1 and W&B 0.30.0 from the preparation code's dependencies. Cache builds use disk space beyond the raw data. Each full build requires a matching bounded estimate and retains at least 20 GB of free space.

## Datasets used in the paper

| Dataset | Files used in the experiments |
|---|---|
| ROAD-Waymo | The ROAD behavior annotation JSON `road_waymo_trainval_v1.0.json`, matching Waymo Perception v2.0.1 Parquet components, and a clip-to-segment and pedestrian association index. Native sensor files follow `training/<component>/<segment>.parquet`. The paper uses its own clip-grouped train and validation split over the annotated ROAD population. [Waymo dataset downloads](https://waymo.com/open/download/) · [ROAD-Waymo project](https://github.com/salmank255/Road-waymo-dataset) |
| LOKI | The release used here has flat `scenario_*` folders with `image_*.png`, `label2d_*.json`, `label3d_*.txt`, `pc_*.ply`, and `odom_*.txt`. The paper splits by scenario. [LOKI dataset](https://usa.honda-ri.com/loki) |
| Euro-PVI | The benchmark combines trajectories, RGB, and LiDAR depth from the original release with the paper's 1,000-track annotation and fold bundle. [Required files](#euro-pvi-benchmark-inputs) |
