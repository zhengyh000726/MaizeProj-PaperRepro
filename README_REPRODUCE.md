# Reproducing the Paper

This repository accompanies the paper **“An Improved YOLO26-Based Instance Segmentation Method for Maize Seedlings and Weeds in Complex Environments.”**

GitHub repository: https://github.com/zhengyh000726/MaizeProj-PaperRepro

It contains the training, evaluation, efficiency-benchmark, and visualization code used for the YOLO26n-seg baseline, the PGSA-SPPF and C2PSCA ablations, the proposed combined model, the YOLOv8n-seg/YOLO11n-seg comparison models, and the RTMDet-Ins-Tiny baseline.

> **Scope of this package.** Dataset images are not included. Trained checkpoints for every model in the comparison and ablation tables are included under `weights/`, together with the COCO-pretrained weights required for transfer learning. Reference evaluation outputs are provided under `reference_results/` so that every reported table can be checked without retraining.

---

## 1. Paper-to-code map

| Paper item | Code / configuration | Training output | Bundled trained checkpoint |
|---|---|---|---|
| YOLO26n-seg baseline | `ultralytics/cfg/models/26/yolo26-seg.yaml` | `runs/maize811/baseline_811_s42/weights/best.pt` | `weights/YOLO26n-seg_baseline_811_s42.pt` |
| +PGSA-SPPF | `ultralytics/cfg/models/26/yolo26-seg-PGSA.yaml` | `runs/maize811/LSKA_811_s42/weights/best.pt` | `weights/YOLO26n-seg_PGSA-SPPF_811_s42.pt` |
| +C2PSCA | `ultralytics/cfg/models/26/yolo26-seg-C2PSCA.yaml` | `runs/maize811/C2PSCA_811_s42/weights/best.pt` | `weights/YOLO26n-seg_C2PSCA_811_s42.pt` |
| Ours: +PGSA-SPPF+C2PSCA | `ultralytics/cfg/models/26/yolo26-seg-PGSAwithC2PSCA.yaml` | `runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt` | `weights/YOLO26n-seg_Ours_PGSA-SPPF_C2PSCA_811_s42.pt` |
| YOLOv8n-seg | `train_code/train_contrast.py` | `runs/contrast811/yolov8n-seg_811_s42/weights/best.pt` | `weights/YOLOv8n-seg_811_s42.pt` |
| YOLO11n-seg | `train_code/train_contrast.py` | `runs/contrast811/yolo11n-seg_811_s42/weights/best.pt` | `weights/YOLO11n-seg_811_s42.pt` |
| RTMDet-Ins-Tiny | `mmdetection/configs/rtmdet/rtmdet-ins-tiny_maize_400e.py` | `mmdetection/runs/rtmdet-ins-tiny_maize_400e/epoch_400.pth` | `weights/RTMDet-Ins-Tiny_maize_400e_epoch400.pth` |
| Test metrics for YOLO models | `train_code/eval_811.py` | — | `eval_summary.csv`, `eval_delta.csv`, `eval_table.html` |
| RTMDet metrics under the same validator | `rtmdet_deploy/ultra_inject.py` | — | `inj_rtmdet_repro.json` |
| Efficiency table | `rtmdet_deploy/bench_efficiency.py` | — | `bench_yolo.json`, `bench_rtmdet.json` |
| Parameter-count audit | `rtmdet_deploy/compare_params.py`, `rtmdet_deploy/ablation_params.py` | — | `compare_params_*.json`, `ablation_params.json` |
| Grad-CAM figures | `rtmdet_deploy/cam_heatmap.py` | — | heatmap images and summary statistics |

The historical training outputs contain `LSKA` because those experiments were trained before the module was renamed to **PGSA-SPPF**. The code preserves `LSKA`/`SPPF_LSKA` aliases so that existing checkpoints remain loadable. The bundled checkpoint filenames use the final paper terminology. All seven trained checkpoints were copied from the server and verified byte-for-byte by SHA-256.

---

## 2. Tested environment

Two environments are required. **Do not mix them in one Python process.**

### 2.1 YOLO training and unified evaluation

Tested on the server with:

- Python 3.10.20
- PyTorch 2.5.1+cu121
- TorchVision 0.20.1+cu121
- Local Ultralytics 8.4.189 (`ultralytics/` in this repository)
- NumPy 2.2.6
- OpenCV 5.0.0
- thop 2.0.20
- NVIDIA A100-PCIE-40GB, CUDA 12.1

The trained `.pt`/`.pth` checkpoints are stored with Git LFS. Clone and fetch the checkpoint objects before running any evaluation:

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

### 2.2 RTMDet / MMDetection

Tested with:

- Python 3.10.22
- PyTorch 2.1.0+cu121
- TorchVision 0.16.0+cu121
- MMDetection 3.3.0
- MMEngine >= 0.10.0
- MMCV >= 2.0.0
- NumPy 1.26.4
- OpenCV 4.11.0
- pycocotools

A compatible environment can be created as follows:

```bash
conda create -n rtmdet python=3.10 -y
conda activate rtmdet
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
pip install openmim
mim install "mmengine>=0.10.0"
mim install "mmcv>=2.0.0"
pip install -e mmdetection
pip install pycocotools pillow opencv-python
```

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
├── test/
│   ├── images/
│   └── labels/
└── annotations/
    ├── train_coco.json
    ├── valid_coco.json
    └── test_coco.json
```

YOLO labels use the standard Ultralytics segmentation format:

```text
class_id x1 y1 x2 y2 x3 y3 ...
```

COCO annotations for RTMDet are included in `rtmdet_deploy/annotations/`. Copy them to the dataset directory before RTMDet training:

```bash
mkdir -p datasets/maize/annotations
cp rtmdet_deploy/annotations/*.json datasets/maize/annotations/
```

Edit `ultralytics/cfg/datasets/maize_811.yaml` and change `path` to the absolute path of your dataset, or create a new YAML with the same fields:

```yaml
path: /absolute/path/to/datasets/maize
train: train/images
val: valid/images
test: test/images
nc: 2
names: ['maize', 'weed']
```

---

## 4. Training

All YOLO-based models use the same protocol:

- 400 epochs
- `patience=0` (run all 400 epochs)
- batch size 64
- image size 640
- seed 42
- `optimizer=auto`
- cosine learning-rate schedule
- `close_mosaic=10`
- AMP enabled
- deterministic mode enabled

Because the total number of iterations is below 10,000, Ultralytics automatically selects AdamW. Do not replace this with MuSGD if you want to match the paper.

Run all commands from the repository root.

### 4.1 YOLO26n-seg baseline

```bash
python train_code/train_811.py \
  --model ultralytics/cfg/models/26/yolo26-seg.yaml \
  --data ultralytics/cfg/datasets/maize_811.yaml \
  --device 0
```

### 4.2 +PGSA-SPPF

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

### 4.4 Ours: +PGSA-SPPF+C2PSCA

```bash
python train_code/train_811.py \
  --model ultralytics/cfg/models/26/yolo26-seg-PGSAwithC2PSCA.yaml \
  --data ultralytics/cfg/datasets/maize_811.yaml \
  --device 0
```

`train_code/train_811.py` now defaults to the combined model, but explicit `--model` is recommended for clarity.

### 4.5 YOLOv8n-seg and YOLO11n-seg

```bash
python train_code/train_contrast.py \
  --models yolov8n-seg,yolo11n-seg \
  --data ultralytics/cfg/datasets/maize_811.yaml \
  --device 0
```

To train only one model:

```bash
python train_code/train_contrast.py --models yolov8n-seg --device 0
```

### 4.6 RTMDet-Ins-Tiny

Use the RTMDet environment and the 400-epoch configuration:

```bash
conda activate rtmdet
cd mmdetection
python tools/train.py configs/rtmdet/rtmdet-ins-tiny_maize_400e.py
```

The expected final checkpoint is:

```text
mmdetection/runs/rtmdet-ins-tiny_maize_400e/epoch_400.pth
```

The same 400-epoch checkpoint is bundled as `weights/RTMDet-Ins-Tiny_maize_400e_epoch400.pth`, so retraining is not required for evaluation.

The included configuration uses repository-relative paths for the COCO-pretrained checkpoint and dataset. If you move the dataset, update `data_root` in the configuration accordingly.

> `rtmdet_deploy/run_all.sh` and `rtmdet_deploy/rtmdet-ins-tiny_maize.py` are legacy 300-epoch / fixed-confidence scripts. They are retained for reference but are **not** the protocol used for the paper tables.

---

## 5. Test-set evaluation

### 5.1 YOLO models

Evaluate all six bundled YOLO checkpoints with one command:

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

Evaluation uses `imgsz=640`, `batch=16`, `conf=0.001`, `iou=0.7`, and `max_det=300`.

### 5.2 Metric definitions

- **P** and **R** are read at the confidence threshold that maximises F1 on each model’s precision–recall curve.
- **F1** is the harmonic mean of P and R at that same operating point.
- **AP50** and **AP50–95** are computed from the precision–recall curves and do not depend on a single manually chosen confidence threshold.
- Parameter counts in the paper use the **fused inference** convention: Conv-BN fusion and removal of unused training-only branches.

### 5.3 RTMDet under the same validator

RTMDet is evaluated by injecting its predictions into the same Ultralytics `SegmentationValidator` used for the YOLO models. The full three-step procedure is documented in:

```text
rtmdet_deploy/README_REPRODUCE_RTMDET.md
```

In short:

```bash
# YOLO environment: export the letterbox canvas
python rtmdet_deploy/ultra_inject.py --mode canvas \
  --data runs/test_eval/paper/data/test.yaml \
  --out rtmdet_deploy/repro/canvases_rtmdet.npz

# RTMDet environment: run inference on the canvas
python rtmdet_deploy/ultra_inject.py --mode rtmdet \
  --data runs/test_eval/paper/data/test.yaml \
  --config mmdetection/configs/rtmdet/rtmdet-ins-tiny_maize_400e.py \
  --checkpoint weights/RTMDet-Ins-Tiny_maize_400e_epoch400.pth \
  --canvases rtmdet_deploy/repro/canvases_rtmdet.npz \
  --out rtmdet_deploy/repro/preds_rtmdet.npz

# YOLO environment: score with the common validator
python rtmdet_deploy/ultra_inject.py --mode npz \
  --data runs/test_eval/paper/data/test.yaml \
  --preds rtmdet_deploy/repro/preds_rtmdet.npz \
  --out rtmdet_deploy/repro/inj_rtmdet_repro.json \
  --tag rtmdet-ins-tiny
```

The reproducible RTMDet Mask AP50–95 value is **56.73**, not 50.73.

---

## 6. Efficiency and parameter-count reproduction

### 6.1 Efficiency benchmark

YOLO models (YOLO environment):

```bash
python rtmdet_deploy/bench_efficiency.py \
  --suite yolo \
  --out rtmdet_deploy/repro/bench_yolo.json \
  --gpu 0
```

RTMDet (RTMDet environment):

```bash
python rtmdet_deploy/bench_efficiency.py \
  --suite rtmdet \
  --config mmdetection/configs/rtmdet/rtmdet-ins-tiny_maize_400e.py \
  --checkpoint weights/RTMDet-Ins-Tiny_maize_400e_epoch400.pth \
  --out rtmdet_deploy/repro/bench_rtmdet.json \
  --gpu 0
```

Benchmark settings:

- input resolution: 640×640;
- batch size: 1;
- GPU: NVIDIA A100-PCIE-40GB;
- warm-up: 30 iterations;
- timed iterations: 200, three repeats, median reported;
- FPS and inference time are **end-to-end** values including preprocessing and post-processing;
- GFLOPs are computed as `2 × MACs` using a Conv2d hook that correctly handles depthwise convolutions.

### 6.2 Parameter counts

```bash
python rtmdet_deploy/compare_params.py \
  --out rtmdet_deploy/repro/compare_params_yolo.json

python rtmdet_deploy/ablation_params.py \
  --out rtmdet_deploy/repro/ablation_params.json
```

For RTMDet, run in the RTMDet environment:

```bash
cd mmdetection
python ../rtmdet_deploy/rtmdet_params_fused.py \
  --config configs/rtmdet/rtmdet-ins-tiny_maize_400e.py \
  --checkpoint ../weights/RTMDet-Ins-Tiny_maize_400e_epoch400.pth \
  --out ../rtmdet_deploy/repro/compare_params_rtmdet.json
```

Expected fused parameter counts:

| Model | Fused Params (M) |
|---|---:|
| YOLO26n-seg | 2.704 |
| +PGSA-SPPF | 2.973 |
| +C2PSCA | 2.656 |
| +PGSA-SPPF+C2PSCA | 2.926 |
| YOLOv8n-seg | 3.385 |
| YOLO11n-seg | 2.850 |
| RTMDet-Ins-Tiny | 5.606 |

---

## 7. Reference results and audit notes

The `reference_results/` directory contains:

- `eval_summary_paper.csv`: the YOLO results used for the manuscript tables;
- `eval_summary_contrast_paper.csv`: the archived YOLOv8n/YOLO11n comparison results;
- `eval_summary_server_audit_20261204.csv`: a fresh server re-evaluation performed on 2026-12-04;
- `bench_yolo.json`, `bench_rtmdet.json`: raw efficiency-benchmark outputs;
- `inj_rtmdet_repro.json`: RTMDet metrics under the common validator;
- `compare_params_yolo.json`, `compare_params_rtmdet.json`: raw/fused parameter audits;
- `ablation_params.json`, `ablation_macs.json`: module-level parameter and computation audits.

### Known consistency notes

1. **RTMDet Mask AP50–95:** the provided pipeline reproducibly returns **56.73**. 
2. **Small re-evaluation deviations:** the fresh server audit differs from the archived manuscript values by at most 0.50 percentage point for any YOLO metric; most differences are below 0.10. Both result sets are included so that readers can distinguish archived paper values from a fresh rerun.
3. **Single-seed results:** the paper reports one seed (42) on one fixed split. No standard deviation is available, so small differences should not be over-interpreted.
4. **P/R comparability:** P and R are measured at model-specific best-F1 operating points. Compare F1 or AP across models rather than ranking models by P alone.

---

## 8. Portability changes in this snapshot

Compared with the original server working directory, this package includes the following reproducibility fixes:

- `train_code/eval_811.py` reports fused parameter counts, maps historical `LSKA` labels to `PGSA-SPPF`, and recognises the bundled paper checkpoints directly;
- `train_code/train_811.py` defaults to the proposed combined model and documents the 400-epoch / no-early-stopping protocol;
- helper scripts derive the repository root dynamically instead of hard-coding `/home/zhengyuhan/MaizeProj`;
- the RTMDet 400-epoch configuration uses repository-relative paths for the pretrained checkpoint and dataset;
- large datasets, training runs, visualization outputs, caches, and IDE files are excluded.

---

## 9. Suggested verification order

1. Run the four YOLO26 dry-runs and confirm that all configurations load.
2. Use the bundled trained checkpoints listed in Section 1, or retrain and place the outputs at the same paths.
3. Run `train_code/eval_811.py` and compare `eval_summary.csv` with `reference_results/`.
4. Run the RTMDet three-step evaluation and compare with `reference_results/inj_rtmdet_repro.json`.
5. Run the efficiency benchmark on the same GPU model and compare with `reference_results/bench_*.json`.
6. Run the parameter audits and confirm the fused counts listed in Section 6.2.

For questions about the RTMDet-specific pipeline, see `rtmdet_deploy/README_REPRODUCE_RTMDET.md`.
