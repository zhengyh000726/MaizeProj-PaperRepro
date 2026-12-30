#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单张（或少量）图片的可视化推理脚本 —— YOLO26n-seg 系列权重。

用途
    - 看某个 best.pt 在一张具体图片上分割出了什么（框 + 掩膜 + 每个实例的置信度/面积）
    - 多个权重跑同一张图，输出并排对比图（论文插图/答辩幻灯片直接用）

示例
    # 单个模型，画在图上
    python train_code/predict_image.py --weights runs/maize/LSKA_fold0_s0 \
        --source datasets/maize/test/images/0004_jpg.rf.ec40936154907870dc0658551ad2f87d.jpg

    # 多个模型对比同一张图（自动生成 并排对比 图）
    python train_code/predict_image.py \
        --weights runs/maize/yolo26n-seg_maize_fold0_s0 runs/maize/LSKA_fold0_s0 runs/maize/C2PSCA_fold0_s0 \
        --source datasets/maize/test/images/0004_jpg.rf.ec40936154907870dc0658551ad2f87d.jpg \
        --out runs/predict/demo

    # 批量跑一个目录，只存标注图
    python train_code/predict_image.py --weights runs/maize/LSKA_fold0_s0 --source datasets/maize/test/images --limit 10

输出（默认 runs/predict/<tag>/）
    <model>_<image>.jpg        画了框和半透明掩膜的标注图
    compare_<image>.jpg        多模型并排对比图（仅 --weights 多于 1 个时）
    detections.csv             每个实例一行：模型/图片/类别/置信度/框/掩膜面积
    masks/<model>_<image>/     每个实例的二值掩膜 PNG（--save-masks 时）
    crops/<model>_<image>/     每个实例的抠图（--save-crops 时）
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:  # 保证 `python train_code/xxx.py` 也能导入项目内 ultralytics
    sys.path.insert(0, str(PROJECT))
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# --------------------------------------------------------------------- 参数
def parse_args():
    ap = argparse.ArgumentParser(description="单图/少量图的可视化推理")
    ap.add_argument("--weights", nargs="+", required=True,
                    help="一个或多个权重：.pt 文件、run 目录（自动取 weights/best.pt）、通配符")
    ap.add_argument("--source", nargs="+", required=True, help="图片路径 / 目录 / 通配符")
    ap.add_argument("--out", default="runs/predict", help="输出根目录")
    ap.add_argument("--tag", default=None, help="输出子目录名，默认用时间戳")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU 阈值")
    ap.add_argument("--device", default="cpu",
                    help="cpu / 0 / 0,1；本机 torchvision 无 CUDA nms，用 GPU 会自动回退 CPU")
    ap.add_argument("--limit", type=int, default=0, help="目录或通配符最多跑几张，0=不限")
    ap.add_argument("--alpha", type=float, default=0.45, help="掩膜透明度 0~1")
    ap.add_argument("--save-masks", action="store_true", help="额外保存每个实例的二值掩膜 PNG")
    ap.add_argument("--save-crops", action="store_true", help="额外保存每个实例的抠图")
    ap.add_argument("--no-labels", action="store_true", help="图上不写类别和置信度文字")
    return ap.parse_args()


# ----------------------------------------------------------------- 路径解析
def resolve_weights(raw: list[str]) -> list[Path]:
    found: list[Path] = []
    for item in raw:
        s = str(item)
        if any(ch in s for ch in "*?["):
            hits = sorted(glob.glob(s))
            if not hits:
                print(f"[warn] 通配符无匹配：{s}")
            for h in hits:
                found.extend(resolve_weights([h]))
            continue
        p = Path(s)
        if not p.is_absolute():
            p = PROJECT / p
        p = p.resolve()
        if p.is_dir():
            cand = p / "weights" / "best.pt"
            if cand.exists():
                found.append(cand)
            else:
                found.extend(sorted(p.rglob("best.pt")))
        elif p.is_file() and p.suffix == ".pt":
            found.append(p)
        else:
            print(f"[warn] 跳过（不存在或不是 .pt）：{p}")
    seen, out = set(), []
    for p in found:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def resolve_images(raw: list[str], limit: int = 0) -> list[Path]:
    found: list[Path] = []
    for item in raw:
        s = str(item)
        if any(ch in s for ch in "*?["):
            found.extend(sorted(Path(h) for h in glob.glob(s)))
            continue
        p = Path(s)
        if not p.is_absolute():
            p = PROJECT / p
        p = p.resolve()
        if p.is_dir():
            found.extend(sorted(x for x in p.iterdir() if x.suffix.lower() in IMG_EXTS))
        elif p.is_file():
            found.append(p)
        else:
            print(f"[warn] 图片不存在：{p}")
    if limit:
        found = found[:limit]
    return found


def model_name(wp: Path) -> str:
    """runs/maize/LSKA_fold0_s0/weights/best.pt -> LSKA_fold0_s0；yolo11n-seg.pt -> yolo11n-seg"""
    return wp.parent.parent.name if wp.parent.name == "weights" else wp.stem


def params_M(model) -> float:
    try:
        return sum(p.numel() for p in model.model.parameters()) / 1e6
    except Exception:
        return float("nan")


# ----------------------------------------------------------------- 画图工具
PALETTE = [(60, 76, 231), (74, 195, 139), (219, 152, 52), (182, 89, 155),
           (60, 152, 219), (182, 178, 52)]


def draw(result, names: list[str], alpha: float, with_labels: bool = True) -> np.ndarray:
    """自己画：框 + 半透明掩膜 + 类别/置信度（比 r.plot() 更可控，颜色按类别固定）"""
    img = result.orig_img.copy()
    h, w = img.shape[:2]
    overlay = img.copy()

    masks = None
    if getattr(result, "masks", None) is not None and result.masks.data is not None:
        masks = result.masks.data.cpu().numpy()
        if masks.shape[1:] != (h, w):  # 还原到原图尺寸
            masks = np.stack([cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) for m in masks])

    boxes = result.boxes
    n = 0 if boxes is None else len(boxes)
    for i in range(n):
        cid = int(boxes.cls[i].item())
        color = PALETTE[cid % len(PALETTE)]
        if masks is not None and i < len(masks):
            m = masks[i] > 0.5
            overlay[m] = color
        if not with_labels:
            continue
        x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[i].tolist()]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        txt = f"{names[cid]} {boxes.conf[i].item():.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, txt, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    if not with_labels:  # 不写字时也要画框
        for i in range(n):
            cid = int(boxes.cls[i].item())
            x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[i].tolist()]
            cv2.rectangle(img, (x1, y1), (x2, y2), PALETTE[cid % len(PALETTE)], 2)

    out = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0) if masks is not None else img
    return out


def put_caption(img: np.ndarray, lines: list[str], pad: int = 34) -> np.ndarray:
    """顶部加一条黑底说明带"""
    h, w = img.shape[:2]
    canvas = np.zeros((h + pad, w, 3), np.uint8)
    canvas[pad:] = img
    for i, t in enumerate(lines[:1]):
        cv2.putText(canvas, t, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def hstack_panels(panels: list[np.ndarray], gap: int = 8) -> np.ndarray:
    h = max(p.shape[0] for p in panels)
    padded = []
    for p in panels:
        if p.shape[0] < h:
            p = cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        padded.append(p)
    sep = np.full((h, gap, 3), 255, np.uint8)
    out = padded[0]
    for p in padded[1:]:
        out = np.hstack([out, sep, p])
    return out


# --------------------------------------------------------------------- 主流程
def main():
    args = parse_args()
    weights = resolve_weights(args.weights)
    images = resolve_images(args.source, args.limit)
    if not weights:
        raise SystemExit("没有解析到任何权重")
    if not images:
        raise SystemExit("没有解析到任何图片")

    tag = args.tag or time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT / out_dir
    out_dir = out_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    models = []
    for wp in weights:
        m = YOLO(str(wp))
        models.append((model_name(wp), wp, m, params_M(m)))
        print(f"[load] {model_name(wp):28s} {params_M(m):.3f}M  classes={list(m.names.values())}")

    rows = []
    for img_path in images:
        print(f"\n=== {img_path.name}")
        panels = []
        for name, wp, model, pm in models:
            try:
                res = model.predict(source=str(img_path), imgsz=args.imgsz, conf=args.conf,
                                    iou=args.iou, device=args.device, retina_masks=True,
                                    verbose=False)[0]
            except (NotImplementedError, RuntimeError) as e:
                print(f"[warn] {name} 在 device={args.device} 上失败（{type(e).__name__}），回退 CPU")
                res = model.predict(source=str(img_path), imgsz=args.imgsz, conf=args.conf,
                                    iou=args.iou, device="cpu", retina_masks=True,
                                    verbose=False)[0]

            vis = draw(res, list(model.names.values()), args.alpha, not args.no_labels)
            n = 0 if res.boxes is None else len(res.boxes)
            mean_conf = float(res.boxes.conf.mean().item()) if n else float("nan")
            stem = f"{name}_{img_path.stem}"
            cv2.imwrite(str(out_dir / f"{stem}.jpg"), vis)

            # 面板标题（ASCII，避免 cv2 中文字体问题）
            cap = [f"{name}  |  n={n}  conf={mean_conf:.2f}  {pm:.2f}M"]
            panels.append(put_caption(vis, cap))

            # 逐实例记录
            masks = None
            if getattr(res, "masks", None) is not None and res.masks.data is not None:
                masks = res.masks.data.cpu().numpy()
            h, w = res.orig_img.shape[:2]
            for i in range(n):
                cid = int(res.boxes.cls[i].item())
                x1, y1, x2, y2 = res.boxes.xyxy[i].tolist()
                area = int((masks[i] > 0.5).sum()) if masks is not None and i < len(masks) else 0
                rows.append({"model": name, "image": img_path.name, "class": model.names[cid],
                             "conf": round(float(res.boxes.conf[i].item()), 4),
                             "x1": round(x1, 1), "y1": round(y1, 1),
                             "x2": round(x2, 1), "y2": round(y2, 1),
                             "box_w": round(x2 - x1, 1), "box_h": round(y2 - y1, 1),
                             "mask_area_px": area,
                             "mask_area_pct": round(100 * area / (h * w), 3)})
                if args.save_masks and masks is not None and i < len(masks):
                    md = out_dir / "masks" / stem
                    md.mkdir(parents=True, exist_ok=True)
                    m8 = ((masks[i] > 0.5) * 255).astype(np.uint8)
                    cv2.imwrite(str(md / f"{i:02d}_{model.names[cid]}_{res.boxes.conf[i].item():.2f}.png"), m8)
                if args.save_crops:
                    cd = out_dir / "crops" / stem
                    cd.mkdir(parents=True, exist_ok=True)
                    crop = res.orig_img[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
                    if crop.size:
                        cv2.imwrite(str(cd / f"{i:02d}_{model.names[cid]}_{res.boxes.conf[i].item():.2f}.jpg"), crop)

            print(f"  {name:28s} n={n:3d}  mean_conf={mean_conf:.3f}")

        if len(panels) > 1:
            cv2.imwrite(str(out_dir / f"compare_{img_path.stem}.jpg"), hstack_panels(panels))

    # CSV
    if rows:
        csv_path = out_dir / "detections.csv"
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    else:
        csv_path = None

    # 终端汇总
    print("\n" + "=" * 74)
    print(f"{'model':30s}{'images':>8s}{'instances':>11s}{'mean conf':>11s}{'params':>9s}")
    print("-" * 74)
    for name, wp, model, pm in models:
        sub = [r for r in rows if r["model"] == name]
        confs = [r["conf"] for r in sub]
        print(f"{name[:29]:30s}{len(images):>8d}{len(sub):>11d}"
              f"{(sum(confs) / len(confs) if confs else float('nan')):>11.3f}{pm:>9.3f}")
    print("=" * 74)
    print(f"\n输出目录：{out_dir}")
    if csv_path:
        print(f"实例明细：{csv_path}")
    print("提示：换阈值加 --conf 0.4；想让掩膜更实心加 --alpha 0.7；"
          "多模型并排图在 compare_<图片名>.jpg")


if __name__ == "__main__":
    main()
