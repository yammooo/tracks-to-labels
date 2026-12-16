# Data and artifacts

## Paper artifacts

The bundles below are staged for the paper release. Check [GitHub Releases](https://github.com/yammooo/tracks-to-labels/releases) for published downloads. Until a bundle is posted, request it from the authors via the [repository issue tracker](https://github.com/yammooo/tracks-to-labels/issues). For the ROAD frame mapping, mention which ROAD and Waymo releases you have access to. Access to derived artifacts follows the relevant dataset terms.

| File | Required for | Contents |
|---|---|---|
| `paper-replay.tar.gz` (30 MB) | CPU quick start | Prediction archives for Figure 3 and Tables 1–4, adapted-rule counts, and de-identified timing counts for Table 5. |
| `euro-pvi-protocol.tar.gz` (0.5 MB) | GPU evaluation and CPU head fitting | The paper's annotations, sensor alignment sidecar, five folds, and fitting subsets. |
| `road-full-e11.zip`, `loki-full-e8.zip`, `joint-plain-e6.zip` (about 3 MB each) | GPU evaluation and CPU head fitting | The three paper labeler weights with source normalization. The ROAD and joint archives include their Waymo license and attribution. |
| `euro-pvi-extract.toml` | GPU evaluation | The inference settings and checksums for the distributed checkpoint files. |
| `embeddings.tar.gz` (22 MB) | CPU head fitting | The three models' frozen Euro-PVI embeddings and original logits, with a manifest referencing the checkpoint ZIPs above. |
| `road-waymo-mapping.tar.gz` (1.5 MB) | Build ROAD-Waymo inputs from native data | The verified ROAD clip/frame to Waymo segment/timestamp lookup. |

Download `SHA256SUMS` with the assets and use `sha256sum -c SHA256SUMS` from the directory with the downloaded files. Use file-specific checksums if you downloaded a subset. Extract the archives under `artifacts/` as siblings.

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

The replay uses scored timelines stored as pickle-free NPZ archives. These contain four-state logits, reference labels, valid-timestep masks, and track and recording identifiers. The Qwen file contains its archived first-token class scores. The Tsiakas file contains track-weighted counts by evaluation fold. Timing rows have no track identifiers and store active seconds and agreement counts.

The embedding archives store 128-D post-normalization features, original logits, and aligned references. Their three storage partitions together cover all 1,000 tracks. The same saved plan defines all five fit, validation, and evaluation rotations. The fitter verifies the embedding and checkpoint checksums.

## Euro-PVI benchmark inputs

Request the original Euro-PVI release through the [provider's access form](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/euro-pvi-dataset/request-access-to-euro-pvi-dataset). In [paths.example.toml](paths.example.toml), set `euro_pvi` to the extracted `Euro_PVI/` root with `traj_data/train.json` and `raw_data/seq_train/<sequence>/{images,depth}/`. The loader reads WebP images, camera-registered OpenEXR depth, and trajectory positions in place.

Set `euro_pvi_protocol` to the extracted paper label bundle. `reference-labels.csv` joins to the official data by split, sequence, pedestrian instance ID and frame. It contains the behavior labels and tracked boxes. `camera-frames.csv` supplies matching sensor timestamps, availability flags, and fitted camera yaw. `protocol/fold-plan.json` and the per-fold subset files define the target splits and fitting tracks. Raw sensor files come from the upstream release.

For an existing prepared `ped_intention_1000/` folder, use it for `euro_pvi`, omit `euro_pvi_protocol`, and supply `fold_plan` explicitly.

## Frozen encoders

The GPU workflows need the pinned upstream encoder code and weights. Set both code directories and weight filenames in `paths.toml`. [GPU environment](TRAINING.md#gpu-environment)

| Encoder | Code and weights |
|---|---|
| DINOv3 ViT-B/16 | Code [6876159](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751) and the official LVD-1689M checkpoint `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`. Request weights through the [DINOv3 model page](https://github.com/facebookresearch/dinov3#pretrained-models). |
| Tiny-Utonia | Code [de1f9de](https://github.com/Pointcept/Utonia/tree/de1f9deef4ee65e508d74347f8d0eb848d878abb) and `utonia_tiny.pth` [weight revision 9457f02](https://huggingface.co/Pointcept/Utonia/tree/9457f025e36c7001ee962a542f0d27a5b600e1e7). |

## Native source preparation inputs

| Dataset | Required layout |
|---|---|
| ROAD-Waymo | `road_waymo_trainval_v1.0.json` and Waymo Perception v2.0.1. Under Waymo's `training/`, keep matching segment Parquet files in `camera_image`, `camera_box`, `camera_calibration`, `vehicle_pose`, `lidar`, `lidar_pose`, `lidar_calibration`, `lidar_box` and `camera_to_lidar_box_association`. [ROAD-Waymo project](https://github.com/salmank255/Road-waymo-dataset) · [Waymo dataset downloads](https://waymo.com/open/download/) |
| LOKI | The 644-scenario release with flat `scenario_*` folders containing `image_*.png`, `label2d_*.json`, `label3d_*.txt`, `pc_*.ply` and `odom_*.txt`. [LOKI dataset](https://usa.honda-ri.com/loki) |

ROAD also needs the verified frame mapping from the artifact table. The `mapping.json` SHA-256 is `941eb0c3b28b7ecde2656020c143b4b4eb00f1e01ec241be7feba80ccce906b6`. The 798 annotated ROAD clips use their own IDs. The mapping links them to the native Waymo camera timestamps, and the index uses Waymo's camera-to-LiDAR association to link pedestrian boxes.

## Source training inputs

The trainer expects 4,380 train and 1,110 validation tracks for ROAD-Waymo, and 8,574 train and 1,861 validation tracks for LOKI. Splits are grouped by ROAD clip and LOKI scenario. The [training recipe](configs/source.toml) contains the optimizer, warmup, stopping and microbatch settings.

| Path key | Contents |
|---|---|
| `collection` | `manifest.json` and `tracks/*.npz` with kinematics and native annotations on the 5 Hz grid. |
| `setup` | `setup.json` with grouped splits, train normalization, and verified annotation overrides. |
| `bbox` | Manifest and aligned native 2D-box tracks. |
| `cache` | Feature cache with `manifest.json`, `tracks.json`, `scenes/`, and `arrays/`. The trainer memory-maps the arrays and preserves the source per-token inside-3D-box flag. |

Build these files with the [source preparation instructions](TRAINING.md#prepare-the-source-datasets), or point the configuration at existing compatible caches.
