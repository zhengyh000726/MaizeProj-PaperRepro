# MaizeProj-PaperRepro

This repository contains the official code release for the paper:

**“An Improved YOLO26-Based Instance Segmentation Method for Maize Seedlings and Weeds in Complex Environments.”**

🔗 **Repository:** https://github.com/zhengyh000726/MaizeProj-PaperRepro

---

## What is included

- Training code for the YOLO26n-seg baseline, PGSA-SPPF and C2PSCA ablations, the proposed combined model, and the YOLOv8n-seg / YOLO11n-seg comparison models.
- RTMDet-Ins-Tiny configuration and unified-evaluation utilities.
- All trained checkpoints used in the paper’s comparison and ablation tables, stored with **Git LFS**.
- COCO-pretrained initialization weights.
- Reference evaluation results, efficiency benchmarks, and parameter-count audits.
- A modified local copy of Ultralytics and the required MMDetection configuration.

---

## Dataset acquisition

- Dataset images are **not** included. 
- Our dataset can be downloaded at: https://universe.roboflow.com/zhengyh/maize_and_weed_dataset/dataset/3.
- See [`README_REPRODUCE.md`](README_REPRODUCE.md) for the required 8:1:1 dataset layout.

---

## Quick start

```bash
git clone https://github.com/zhengyh000726/MaizeProj-PaperRepro.git
cd MaizeProj-PaperRepro
git lfs install
git lfs pull
```

The trained `.pt` / `.pth` checkpoints are stored in Git LFS. Without `git lfs pull`, the `weights/` directory will contain only small pointer files.

---

## Reproduction

Full instructions are in [`README_REPRODUCE.md`](README_REPRODUCE.md), including:

- the paper table to code/configuration mapping;
- the two separate Python environments for YOLO and RTMDet/MMDetection;
- dataset preparation;
- training commands;
- unified test-set evaluation;
- efficiency and parameter-count reproduction;
- known consistency notes and reference outputs.

RTMDet-specific details are in [`README_REPRODUCE_RTMDET.md`](README_REPRODUCE_RTMDET.md) and [`rtmdet_deploy/README_REPRODUCE_RTMDET.md`](rtmdet_deploy/README_REPRODUCE_RTMDET.md).

---

## Notes

- The paper uses a fixed 8:1:1 split: 706 training, 88 validation, and 89 test images.
- All YOLO-based models were trained for 400 epochs with `patience=0`, batch size 64, image size 640, and seed 42.
- P and R are read at the best-F1 operating point; AP values are computed from the full precision–recall curve.
- Parameter counts use the fused inference convention.
- Historical run names may contain `LSKA`; the module was renamed to **PGSA-SPPF** for the paper, and compatibility aliases are preserved for loading old checkpoints.
- Five-fold scripts, `run_all.sh`, and fixed-confidence evaluation scripts are not the paper protocol and are excluded from this release.

---

## License

See [`LICENSE`](LICENSE). This snapshot also contains third-party code from Ultralytics and MMDetection; their respective license terms continue to apply.
