"""诊断 2：在 test 上把误差拆开，看 LSKA+C2PSCA 到底丢了什么。

对每个模型在 test 89 张图上做一次预测（conf=0.25），与 GT 多边形按类别做贪心 IoU 匹配：

- TP / FP / FN 计数，per-class（maize / weed）
- 匹配上的实例的平均 mask IoU、平均 box IoU
- 过分割程度：pred_area / gt_area 的中位数（>1 = 掩膜偏大/粘连，<1 = 偏小）
- 小目标（GT 短边 < 32px）上的召回与 IoU —— 杂草小目标占数据集 9.4%

用法：
    python train_code/analyze_fusion_errors.py --device 0 --conf 0.25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np
import torch

from ultralytics import YOLO

RUNS = {
    "baseline": "runs/maize811/baseline_811_s42",
    "C2PSCA": "runs/maize811/C2PSCA_811_s42",
    "LSKA": "runs/maize811/LSKA_811_s42",
    "LSKA+C2PSCA": "runs/maize811/LSKAwithC2PSCA_811_s42",
    "P2P3Gate": "runs/maize811/P2P3Gate_811_s42",
}
CLASSES = ["maize", "weed"]


def load_gt(lbl_path: Path, hw: tuple[int, int]):
    """返回 [(cls, mask_bool, box_xyxy, short_side_px)]。"""
    h, w = hw
    out = []
    if not lbl_path.exists():
        return out
    for line in lbl_path.read_text().strip().splitlines():
        v = line.split()
        if len(v) < 7:
            continue
        cls = int(float(v[0]))
        pts = np.array([float(x) for x in v[1:]], dtype=np.float32)
        pts[0::2] *= w
        pts[1::2] *= h
        poly = pts.reshape(-1, 2).astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [poly], 1)
        x0, y0 = poly.min(0)
        x1, y1 = poly.max(0)
        out.append((cls, m.astype(bool), np.array([x0, y0, x1, y1], np.float32), float(min(x1 - x0, y1 - y0))))
    return out


def iou_m(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / union if union else 0.0


def iou_b(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x1 - x0), max(0.0, y1 - y0)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="runs/analysis/fusion_errors.json")
    ap.add_argument("--runs", default="", help="自定义模型列表，格式 name=run_dir,name=run_dir；留空用默认表")
    args = ap.parse_args()

    runs_map = RUNS
    if args.runs:
        runs_map = dict(x.split("=", 1) for x in args.runs.split(","))

    img_dir = PROJECT / "datasets" / "maize" / "test" / "images"
    lbl_dir = PROJECT / "datasets" / "maize" / "test" / "labels"
    imgs = sorted(img_dir.glob("*"))
    gts = []
    for p in imgs:
        im = cv2.imread(str(p))
        gts.append(load_gt(lbl_dir / (p.stem + ".txt"), im.shape[:2]))

    report = {}
    for name, rel in runs_map.items():
        model = YOLO(str(PROJECT / rel / "weights" / "best.pt"))
        res = model.predict(
            [str(p) for p in imgs], imgsz=args.imgsz, conf=args.conf, iou=0.7, device=args.device,
            retina_masks=True, verbose=False, batch=16,
        )
        per = {c: {"tp": 0, "fp": 0, "fn": 0, "ious": [], "bious": [], "area_ratio": [], "small_n": 0, "small_tp": 0,
                   "fp_near": 0, "fp_bg": 0, "fp_dup": 0, "conf_tp": [], "conf_fp": [],
                   "bins": {b: [0, 0] for b in ("lt16", "16_32", "32_64", "ge64")}} for c in CLASSES}
        for r, gt in zip(res, gts):
            H, W = r.orig_shape
            pm = r.masks.data.cpu().numpy().astype(bool) if r.masks is not None else np.zeros((0, H, W), bool)
            pb = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
            pc = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros((0,), int)
            pconf = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros((0,), float)
            for ci, cname in enumerate(CLASSES):
                g = [x for x in gt if x[0] == ci]
                pidx = [i for i in range(len(pc)) if pc[i] == ci]
                used = set()
                for gi, (_, gm, gb, short) in enumerate(g):
                    best, bj = 0.0, -1
                    for j in pidx:
                        if j in used:
                            continue
                        v = iou_m(gm, pm[j])
                        if v > best:
                            best, bj = v, j
                    d = per[cname]
                    if short < 32:
                        d["small_n"] += 1
                    binname = "lt16" if short < 16 else "16_32" if short < 32 else "32_64" if short < 64 else "ge64"
                    d["bins"][binname][0] += 1
                    if best >= 0.5:
                        used.add(bj)
                        d["tp"] += 1
                        d["conf_tp"].append(float(pconf[bj]))
                        d["ious"].append(best)
                        d["bious"].append(iou_b(gb, pb[bj]))
                        d["area_ratio"].append(pm[bj].sum() / max(1, gm.sum()))
                        if short < 32:
                            d["small_tp"] += 1
                        d["bins"][binname][1] += 1
                    else:
                        d["fn"] += 1
                # 把 FP 拆成"贴错位置的近似命中"(与某 GT 有 0.1~0.5 重叠) 与"纯背景幻觉"
                tp_masks = [pm[j] for j in used]
                for j in pidx:
                    if j in used:
                        continue
                    d["conf_fp"].append(float(pconf[j]))
                    if tp_masks and max(iou_m(m2, pm[j]) for m2 in tp_masks) >= 0.3:
                        d["fp_dup"] += 1
                    best_any = 0.0
                    for _, gm2, _, _ in gt:
                        v = iou_m(gm2, pm[j])
                        if v > best_any:
                            best_any = v
                    d["fp"] += 1
                    if best_any >= 0.1:
                        d["fp_near"] += 1
                    else:
                        d["fp_bg"] += 1
        agg = {}
        for c in CLASSES:
            d = per[c]
            ngt = d["tp"] + d["fn"]
            agg[c] = {
                "gt": ngt,
                "tp": d["tp"],
                "fp": d["fp"],
                "fn": d["fn"],
                "recall": d["tp"] / max(1, ngt),
                "precision": d["tp"] / max(1, d["tp"] + d["fp"]),
                "maskIoU_tp": float(np.mean(d["ious"])) if d["ious"] else 0.0,
                "boxIoU_tp": float(np.mean(d["bious"])) if d["bious"] else 0.0,
                "area_ratio_med": float(np.median(d["area_ratio"])) if d["area_ratio"] else 0.0,
                "small_n": d["small_n"],
                "small_recall": d["small_tp"] / max(1, d["small_n"]),
                "recall_by_size": {b: (v[1] / v[0] if v[0] else float("nan")) for b, v in d["bins"].items()},
                "n_by_size": {b: v[0] for b, v in d["bins"].items()},
                "fp_near": d["fp_near"],
                "fp_bg": d["fp_bg"],
                "fp_dup": d["fp_dup"],
                "conf_tp": float(np.mean(d["conf_tp"])) if d["conf_tp"] else 0.0,
                "conf_fp": float(np.mean(d["conf_fp"])) if d["conf_fp"] else 0.0,
            }
        report[name] = agg
        del model
        torch.cuda.empty_cache()

    out = PROJECT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    hdr = f"{'':12s}{'TP':>6s}{'FP':>6s}{'FPnear':>8s}{'FPbg':>6s}{'FN':>6s}{'R':>7s}{'P':>7s}{'maskIoU':>9s}{'boxIoU':>8s}{'area':>7s}{'smallR':>8s}"
    for c in CLASSES:
        print(f"\n=== {c} @conf={args.conf} ===")
        print(hdr)
        for n in runs_map:
            d = report[n][c]
            print(
                f"{n:12s}{d['tp']:6d}{d['fp']:6d}{d['fp_near']:8d}{d['fp_bg']:6d}{d['fn']:6d}{d['recall']*100:7.2f}{d['precision']*100:7.2f}"
                f"{d['maskIoU_tp']*100:9.2f}{d['boxIoU_tp']*100:8.2f}{d['area_ratio_med']:7.2f}{d['small_recall']*100:8.2f}"
            )
    print("\n--- 按 GT 短边分档的召回 ---")
    bl = ("lt16", "16_32", "32_64", "ge64")
    for c in CLASSES:
        ns = report[list(runs_map)[0]][c]["n_by_size"]
        print(f"  {c}: 样本数 " + "  ".join(f"{b}={ns[b]}" for b in bl))
        for n in runs_map:
            rr = report[n][c]["recall_by_size"]
            print(f"    {n:14s}" + "".join(f"{rr[b]*100:8.1f}" for b in bl))
    print(f"\njson -> {out}")


if __name__ == "__main__":
    main()
