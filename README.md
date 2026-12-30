# MaizeProj-PaperRepro

This repository contains the official code release for the paper:

**“Direction-Aware Feature Enhancement for Lightweight Maize Seedling–Weed Instance Segmentation”**

🔗 **Repository:** https://github.com/zhengyh000726/MaizeProj-PaperRepro

---

## What is included

- Training code for the YOLO26n-seg baseline, the GSA-SPPF and C2PSCA ablations, the proposed DAFE-YOLO, and the YOLOv8n-seg / YOLO11n-seg / YOLOv5n-seg / YOLOv12n-seg comparison models.
- Three-seed scheduling and aggregation scripts for seeds 42, 0 and 1, so that every reported metric can be reproduced as a mean with a sample standard deviation.
- Evaluation, efficiency-benchmark, parameter-count, PR-curve, size–accuracy and dot-and-whisker plotting utilities under `rtmdet_deploy/`.
- All trained checkpoints used in the comparison and ablation tables, plus the COCO-pretrained initialization weights, stored with **Git LFS**.
- Reference evaluation results, three-seed metric tables, efficiency benchmarks and parameter-count audits under `reference_results/`.
- A modified local copy of Ultralytics, together with the YOLOv5 v7.0 reproduction chain under `yolov5_v7/`.

---

## Dataset acquisition

- Dataset images are **not** included.
- Our dataset can be downloaded at: https://universe.roboflow.com/zhengyh/maize_and_weed_dataset/dataset/3.
- See [`README_REPRODUCE.md`](README_REPRODUCE.md) for the required 8:1:1 dataset layout.
- Place the dataset under `datasets/maize/`; the data YAML already uses a repository-relative path, so no configuration edit is needed.

---

## Quick start

```bash
git clone https://github.com/zhengyh000726/MaizeProj-PaperRepro.git
cd MaizeProj-PaperRepro
git lfs install
git lfs pull
```

The trained `.pt` checkpoints are stored in Git LFS. Without `git lfs pull`, the `weights/` directory will contain only small pointer files.

---

## Reproduction

Full instructions are in [`README_REPRODUCE.md`](README_REPRODUCE.md), including:

- the paper table to code/configuration mapping;
- the tested Python environment and the YOLOv5 v7.0 exception;
- dataset preparation;
- training commands for the six models and the three seeds;
- test-set evaluation and three-seed aggregation;
- PR-curve, size–accuracy and dot-and-whisker figure reproduction;
- efficiency and parameter-count reproduction;
- known consistency notes and reference outputs.

---

## Notes

- The paper uses a fixed 8:1:1 split: 706 training, 88 validation and 89 test images.
- All YOLO-based models were trained for 400 epochs with `patience=0`, batch size 64, image size 640, and seeds 42, 0 and 1.
- Results are reported as the mean over the three seeds; the manuscript text uses the mean, and the tables additionally give the sample standard deviation.
- P and R are read at the best-F1 operating point; AP values are computed from the full precision–recall curve.
- Parameter counts use the fused inference convention.

---

## License

See [`LICENSE`](LICENSE). This snapshot also contains third-party code from Ultralytics; its license terms continue to apply.
