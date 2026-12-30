# Reproducing the Paper

This repository accompanies the paper **“Direction-Aware Feature Enhancement for Lightweight Maize Seedling–Weed Instance Segmentation”**

GitHub repository: https://github.com/zhengyh000726/MaizeProj-PaperRepro

It contains the training, evaluation, efficiency-benchmark and visualization code used for the YOLO26n-seg baseline, the GSA-SPPF and C2PSCA ablations, the proposed DAFE-YOLO, and the YOLOv8n-seg, YOLO11n-seg, YOLOv5n-seg and YOLOv12n-seg comparison models.

> **Scope of this package.** Dataset images are not included. Trained checkpoints for every model in the comparison and ablation tables are included under `weights/`, together with the COCO-pretrained weights required for transfer learning. Reference evaluation outputs, three-seed metric tables and plot-data long tables are provided under `reference_results/` so that every reported table and figure can be checked without retraining.

---

## 1. Paper-to-code map

| Paper item | Code / configuration | Training output | Bundled trained checkpoint |
|---|---|---|---|
| YOLO26n-seg baseline | `ultralytics/cfg/models/26/yolo26-seg.yaml` | `runs/maize811/baseline_811_s42/weights/best.pt` | `weights/YOLO26n-seg_baseline_811_s42.pt` |
| +GSA-SPPF | `ultralytics/cfg/models/26/yolo26-seg-PGSA.yaml` | `runs/maize811/LSKA_811_s42/weights/best.pt` | `weights/YOLO26n-seg_PGSA-SPPF_811_s42.pt` |
| +C2PSCA | `ultralytics/cfg/models/26/yolo26-seg-C2PSCA.yaml` | `runs/maize811/C2PSCA_811_s42/weights/best.pt` | `weights/YOLO26n-seg_C2PSCA_811_s42.pt` |
| Ours: DAFE-YOLO | `ultralytics/cfg/models/26/yolo26-seg-PGSAwithC2PSCA.yaml` | `runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt` | `weights/YOLO26n-seg_Ours_PGSA-SPPF_C2PSCA_811_s42.pt` |
| YOLOv8n-seg, YOLO11n-seg, YOLOv12n-seg | `train_code/train_contrast.py` | `runs/contrast811/<tag>_811_s<seed>/weights/best.pt` | `weights/YOLOv8n-seg_811_s42.pt`, `weights/YOLO11n-seg_811_s42.pt`, `weights/yolov12n-seg.pt` |
| YOLOv5n-seg | `yolov5_v7/` (official YOLOv5 v7.0 chain) | `yolov5_v7/runs/` | `weights/yolov5n-seg.pt` |
| Test metrics for YOLO models | `train_code/eval_811.py`, `train_code/eval_on_test.py` | — | `eval_summary.csv`, `eval_delta.csv`, `eval_table.html` |
| Three-seed scheduling and aggregation | `train_code/seed_scheduler*.py`, `train_code/seed_aggregate.py`, `train_code/aggregate_full_metrics.py`, `train_code/aggregate_ablation_metrics_full.py` | — | `reference_results/seeds_3seed/` |
| Efficiency table | `rtmdet_deploy/bench_efficiency.py` | — | `reference_results/efficiency_6models/` |
| Parameter-count audit | `rtmdet_deploy/compare_params.py`, `rtmdet_deploy/ablation_params.py` | — | `reference_results/ablation_params.json`, `reference_results/compare_params_yolo.json` |
| Grad-CAM figures | `rtmdet_deploy/cam_heatmap.py`, `rtmdet_deploy/cam_heatmap_6models.py`, `rtmdet_deploy/make_cam_grid_6models.py` | — | heatmap images and summary statistics |
| PR curves | `rtmdet_deploy/export_pr_curves.py`, `rtmdet_deploy/plot_pr_curves.py`, `rtmdet_deploy/repro/export_pr_v5.py` | — | `reference_results/plot_data/` |
| Size–accuracy and dot-and-whisker figures | `rtmdet_deploy/plot_size_ap.py`, `rtmdet_deploy/plot_ablation_dotbar.py`, `rtmdet_deploy/plot_comparison_dotbar.py` | — | `reference_results/plot_data/` |

The historical training outputs contain `LSKA` because those experiments were trained before the module was renamed to **GSA-SPPF** (PGSA-SPPF in the configuration filenames). The code preserves `LSKA` / `SPPF_LSKA` aliases so that existing checkpoints remain loadable.

---

## 2. Tested environment

Tested on the server with:

- Python 3.10.20
- PyTorch 2.5.1+cu121
- TorchVision 0.20.1+cu121
- Local Ultralytics 8.4.189 (`ultralytics/` in this repository)
- NumPy 2.2.6
- OpenCV 5.0.0
- thop 2.0.20
- NVIDIA A100-PCIE-40GB, CUDA 12.1

The trained `.pt` checkpoints are stored with Git LFS. Clone and fetch the checkpoint objects before running any evaluation:

```bash
git clone https://github.com/zhengyh000726/MaizeProj-PaperRepro.git
cd MaizeProj-PaperRepro
git lfs install
git lfs pull
```

Without `git lfs pull`, the `weights/` directory contains only small LFS pointer files.

From the repository root:

```bash
python -m pip install -e .
python -m pip install thop
```

The training scripts insert the repository root into `sys.path`, so they import this local modified Ultralytics package rather than a separately installed upstream copy.

**YOLOv5n-seg exception.** The YOLOv5n-seg comparison model follows the official YOLOv5 v7.0 chain, which is not compatible with the Ultralytics 8.x validator used by the other five models. Its predictions are therefore exported separately by `yolov5_v7/export_preds.py` and scored with the common validator through `rtmdet_deploy/repro/eval_npz_perclass.py`. Keep this chain in its own Python process: mixing the 8.4.189 and 8.4.26 module caches in one process shifts the reported AP by a few tenths of a point.

---

## 3. Dataset preparation

The paper uses a fixed 8:1:1 split:

- `train`: 706 images
- `valid`: 88 images
- `test`: 89 images
- classes: `maize`, `weed`

Arrange the dataset as follows:

```text
datasets/maize/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

YOLO labels use the standard Ultralytics segmentation format:

```text
class_id x1 y1 x2 y2 x3 y3 ...
```

The data YAML already uses a repository-relative path, so **no editing is required** when the dataset is placed at the location shown above:

```yaml
# ultralytics/cfg/datasets/maize_811.yaml
path: datasets/maize
train: train/images
val: valid/images
test: test/images
nc: 2
names: ['maize', 'weed']
```

`train`, `val`, and `test` are resolved relative to `path`. Ultralytics resolves a relative `path` against the **current working directory**, not against the YAML file location; therefore run all commands from the repository root. Both training scripts additionally switch to the repository root at startup, so `datasets/maize` is found even when a script is launched from a subdirectory. Do not use `../datasets/maize` — from the repository root that resolves to a directory **outside** the repository.

If your dataset is stored elsewhere, point `--data` at your own YAML with an absolute `path` instead of editing the bundled file:

```bash
python train_code/train_811.py --data /absolute/path/to/my_dataset.yaml --device 0
```

---

## 4. Training

All YOLO-based models use the same protocol:

- 400 epochs
- `patience=0` (run all 400 epochs)
- batch size 64
- image size 640
- seeds 42, 0 and 1
- `optimizer=auto`
- cosine learning-rate schedule
- `close_mosaic=10`
- AMP enabled
- deterministic mode enabled

Because the total number of iterations is below 10,000, Ultralytics automatically selects AdamW. Do not replace this with MuSGD if you want to match the paper. The three seeds are launched by `train_code/seed_scheduler.py`, `train_code/seed_scheduler_new.py` and `train_code/seed_scheduler_ablation.py`, and collected by `train_code/seed_aggregate.py`.

Run all commands from the repository root.

### 4.1 YOLO26n-seg baseline

```bash
python train_code/train_811.py \
  --model ultralytics/cfg/models/26/yolo26-seg.yaml \
  --data ultralytics/cfg/datasets/maize_811.yaml \
  --device 0
```

### 4.2 +GSA-SPPF

```bash
python train_code/train_811.py \
  --model ultralytics/cfg/models/26/yolo26-seg-PGSA.yaml \
  --data ultralytics/cfg/datasets/maize_811.yaml \
  --device 0
```

### 4.3 +C2PSCA

```bash
python train_code/train_811.py \
  --model ultralytics/cfg/models/26/yolo26-seg-C2PSCA.yaml \
  --data ultralytics/cfg/datasets/maize_811.yaml \
  --device 0
```

### 4.4 Ours: DAFE-YOLO

```bash
python train_code/train_811.py \
  --model ultralytics/cfg/models/26/yolo26-seg-PGSAwithC2PSCA.yaml \
  --data ultralytics/cfg/datasets/maize_811.yaml \
  --device 0
```

`train_code/train_811.py` defaults to the combined model, but explicit `--model` is recommended for clarity.

### 4.5 Comparison models

```bash
python train_code/train_contrast.py \
  --models yolov8n-seg,yolo11n-seg,yolo12n-seg \
  --data ultralytics/cfg/datasets/maize_811.yaml \
  --device 0
```

To train only one model:

```bash
python train_code/train_contrast.py --models yolov8n-seg --device 0
```

YOLOv5n-seg uses the separate `yolov5_v7/` chain; see `yolov5_v7/data/maize811.yaml` and `yolov5_v7/export_preds.py`.

---

## 5. Test-set evaluation

### 5.1 YOLO models

Evaluate the bundled YOLO checkpoints with one command:

```bash
python train_code/eval_811.py \
  --weights \
    weights/YOLO26n-seg_baseline_811_s42.pt \
    weights/YOLO26n-seg_PGSA-SPPF_811_s42.pt \
    weights/YOLO26n-seg_C2PSCA_811_s42.pt \
    weights/YOLO26n-seg_Ours_PGSA-SPPF_C2PSCA_811_s42.pt \
    weights/YOLOv8n-seg_811_s42.pt \
    weights/YOLO11n-seg_811_s42.pt \
  --splits test \
  --device 0 \
  --out runs/test_eval/paper
```

Do not use `weights/*.pt` here, because that wildcard would also include the COCO-pretrained initialization weights. If you retrain the models, the original run directories can still be passed to `--weights` in place of the bundled filenames.

The script writes:

- `eval_summary.csv`: absolute metrics for every model;
- `eval_delta.csv`: differences relative to the baseline;
- `eval_table.html`: a human-readable comparison table;
- `eval.json`: the same results plus evaluation arguments.

Evaluation uses `imgsz=640`, `batch=16`, `conf=0.001`, `iou=0.7`, and `max_det=300`. YOLOv5n-seg predictions are injected into the same `SegmentationValidator` through the `yolov5_v7/` export chain so that all six models share one evaluation protocol.

### 5.2 Three-seed aggregation

`train_code/aggregate_full_metrics.py` and `train_code/aggregate_ablation_metrics_full.py` combine the per-seed runs into the mean and sample standard deviation (`ddof=1`) tables stored in `reference_results/seeds_3seed/`. The manuscript text reports the mean only; the tables additionally list the standard deviation.

### 5.3 Metric definitions

- **P** and **R** are read at the confidence threshold that maximises F1 on each model's precision–recall curve.
- **F1** is the harmonic mean of P and R at that same operating point.
- **AP50** and **AP50–95** are computed from the precision–recall curves and do not depend on a single manually chosen confidence threshold.
- AP50 is the average precision at an IoU threshold of 0.5; AP50–95 averages AP over IoU thresholds from 0.5 to 0.95 in steps of 0.05. Both box-based and mask-based AP are reported.
- Parameter counts in the paper use the **fused inference** convention: Conv–BN fusion and removal of unused training-only branches.

---

## 6. Efficiency and parameter-count reproduction

### 6.1 Efficiency benchmark

```bash
python rtmdet_deploy/bench_efficiency.py \
  --suite yolo \
  --out rtmdet_deploy/repro/bench_yolo.json \
  --gpu 0
```

Benchmark settings:

- input resolution: 640×640;
- batch size: 1;
- GPU: NVIDIA A100-PCIE-40GB;
- warm-up before timing;
- FPS and inference time are **end-to-end** values including preprocessing and post-processing;
- GFLOPs are computed as `2 × MACs` using a Conv2d hook that correctly handles depthwise convolutions;
- parameter counts use the fused inference convention.

The six-model efficiency tables are archived in `reference_results/efficiency_6models/`.

### 6.2 Parameter counts

```bash
python rtmdet_deploy/compare_params.py \
  --out rtmdet_deploy/repro/compare_params_yolo.json

python rtmdet_deploy/ablation_params.py \
  --out rtmdet_deploy/repro/ablation_params.json
```

---

## 7. Figure reproduction

All plotting scripts share one style: DejaVu Serif fonts, dashed grid lines and the colour set defined in `rtmdet_deploy/plot_pr_curves.py`.

- **PR curves.** `rtmdet_deploy/export_pr_curves.py` reads the official `prec_values` from `SegmentMetrics.box` and `SegmentMetrics.seg`; `rtmdet_deploy/repro/export_pr_v5.py` handles the YOLOv5 v7.0 chain in a separate process; `rtmdet_deploy/plot_pr_curves.py` draws the 2×3 panel figure.
- **Size–accuracy.** `rtmdet_deploy/plot_size_ap.py` combines `reference_results/efficiency_6models/` with the three-seed AP50 means.
- **Dot-and-whisker.** `rtmdet_deploy/plot_ablation_dotbar.py` and `rtmdet_deploy/plot_comparison_dotbar.py` draw the ablation and comparison tables; each dot is the three-seed mean and each whisker is the sample standard deviation.
- **Grad-CAM / LayerCAM.** `rtmdet_deploy/cam_heatmap_6models.py`, `rtmdet_deploy/make_cam_grid_6models.py`, `rtmdet_deploy/layercam_heatmap.py` and `rtmdet_deploy/make_layercam_report.py` produce the six-model heatmap grids.

The long-form CSV data behind every figure are in `reference_results/plot_data/`.

---

## 8. Reference results and audit notes

The `reference_results/` directory contains:

- `eval_summary_paper.csv`, `eval_summary_contrast_paper.csv`, `eval_summary_server_audit_20261204.csv`: archived single-seed evaluation results;
- `seeds_3seed/`: three-seed mean and sample standard deviation tables for the comparison and ablation experiments;
- `efficiency_6models/`: the six-model efficiency benchmark;
- `plot_data/`: long-form CSV data for the PR-curve, size–accuracy and dot-and-whisker figures;
- `ablation_params.json`, `ablation_macs.json`, `compare_params_yolo.json`: module-level and fused parameter audits.

### Known consistency notes

1. **Small re-evaluation deviations:** the fresh server audit differs from the archived manuscript values by at most 0.50 percentage point for any YOLO metric; most differences are below 0.10. Both result sets are included so that readers can distinguish archived paper values from a fresh rerun.
2. **Three-seed reporting:** the current paper reports the mean over seeds 42, 0 and 1 on one fixed split; the tables also give the sample standard deviation. The archived single-seed CSVs are kept for traceability only.
3. **P/R comparability:** P and R are measured at model-specific best-F1 operating points. Compare F1 or AP across models rather than ranking models by P alone.

---

## 9. Suggested verification order

1. Run the four YOLO26 dry-runs and confirm that all configurations load.
2. Use the bundled trained checkpoints listed in Section 1, or retrain and place the outputs at the same paths.
3. Run `train_code/eval_811.py` and compare `eval_summary.csv` with `reference_results/`.
4. Run the three-seed aggregation and compare with `reference_results/seeds_3seed/`.
5. Run the efficiency benchmark on the same GPU model and compare with `reference_results/efficiency_6models/`.
6. Regenerate the figures from `reference_results/plot_data/` with the scripts listed in Section 7.
