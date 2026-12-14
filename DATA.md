# Data and replay inputs

## CPU replay bundle

Keep the bundle outside Git and point `--inputs` to its root. The budget replay uses the saved validation and evaluation predictions for each model, fold, and target training budget. It runs without a GPU, pretrained encoder weights, or sensor caches.

```text
replay-bundle/
  euro-pvi/
    <model>/fold-00/budget-0000-draw-00/
      development-predictions.npz
      assessment-predictions.npz
  qwen-report.json
  timing-tracks.csv
  timing-workload.json
```

- Model directories are `road-full-e11`, `loki-full-e8`, `joint-plain-e6`, and `road-loki-mean`. Include folds 00–04 with matching draw indices and budgets 0000, 0025, 0050, 0100, and 0250. Each NPZ contains `logits`, `targets`, and `gt_valid` on a shared grid. The `offsets` array marks each track's span and `metadata` is a JSON list with its `locator` and timestamp `group`.
- `qwen-report.json` supplies the two external baseline lines in the budget figure from the saved Qwen evaluation.
- `timing-tracks.csv` contains one row per timed track with `arm,review_status,active_seconds,tn,fp,fn,tp`. The four counts compare the submitted binary labels with the reference at scored timesteps. `timing-workload.json` gives the full-population `skip_tracks`, `partial_tracks`, `blank_tracks`, and `skip_error`, plus `calibration_tracks`.

Access to per-track evaluation artifacts is subject to the dataset and annotation release terms. The repository contains the replay code.

## Datasets used in the paper

| Dataset | Files used in the experiments |
|---|---|
| ROAD-Waymo | The ROAD behavior annotation JSON `road_waymo_trainval_v1.0.json`, matching Waymo Perception v2.0.1 Parquet components, and a clip-to-segment and pedestrian association index. Native sensor files follow `training/<component>/<segment>.parquet`. The paper uses its own clip-grouped train and validation split over the annotated ROAD population. [Waymo dataset downloads](https://waymo.com/open/download/) · [ROAD-Waymo project](https://github.com/salmank255/Road-waymo-dataset) |
| LOKI | The release used here has flat `scenario_*` folders with `image_*.png`, `label2d_*.json`, `label3d_*.txt`, `pc_*.ply`, and `odom_*.txt`. The paper splits by scenario. [LOKI dataset](https://usa.honda-ri.com/loki) |
| Euro-PVI | The benchmark uses the 1,000-track behavior annotation supplement with `labels/frames.csv` and per-sequence `annotations.json`, RGB and LiDAR under `sequences/train/`. The binary rule baseline also consumes each sequence's road segmentation masks. [Upstream Euro-PVI dataset](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/euro-pvi-dataset) |
