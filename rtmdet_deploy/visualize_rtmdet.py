# -*- coding: utf-8 -*-
"""
RTMDet-Ins 测试集可视化脚本(配色与 ultralytics 预测一致)
========================================================
将 RTMDet-Ins 的测试集预测掩码/框画在图上, 保存到
MaizeProj/visualization/rtmdet-ins-tiny/, 命名与原测试图一致,
方便拷回本地后与 fuse / yolo26n-seg 等模型一起生成 _comparison_grid。

用法(在 mmdetection 根目录):
    python ../rtmdet_deploy/visualize_rtmdet.py \
        --config configs/rtmdet/rtmdet-ins-tiny_maize.py \
        --checkpoint runs/rtmdet-ins-tiny_maize/epoch_300.pth \
        --images ../datasets/maize/test/images \
        --out ../visualization/rtmdet-ins-tiny --conf 0.25
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from mmengine.config import Config
from mmdet.apis import init_detector, inference_detector


def build_palette():
    """与 ultralytics Colors 调色板一致(BGR), 保证对比图颜色统一。"""
    try:
        from ultralytics.utils.plotting import Colors
        return [tuple(reversed(c)) for c in Colors().palette]
    except Exception:
        hexs = ["042AFF", "0BDBEB", "F3F3F3", "00DFB7", "111F68", "FF6FDD",
                "FF444F", "CCED00", "00F344", "BD00FF"]
        return [tuple(reversed(tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))))
                for c in hexs]


CLASS_NAMES = ("maize", "weed")
PALETTE = build_palette()
ALPHA = 0.45


def draw_result(img_bgr, pred, score_thr=0.25):
    vis = img_bgr.copy()
    overlay = img_bgr.copy()
    pred = pred.pred_instances
    scores = pred.scores.cpu().numpy()
    labels = pred.labels.cpu().numpy()
    keep = scores >= score_thr

    # 掩码
    if pred.masks is not None:
        masks = getattr(pred.masks, "tensor", pred.masks).cpu().numpy()
        for i in np.where(keep)[0]:
            m = masks[i].astype(np.uint8)
            color = PALETTE[int(labels[i]) % len(PALETTE)]
            contour, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.fillPoly(overlay, contour, color)
            cv2.polylines(vis, contour, True, color, 2)
        vis = cv2.addWeighted(overlay, ALPHA, vis, 1 - ALPHA, 0)
        for i in np.where(keep)[0]:
            m = masks[i].astype(np.uint8)
            contour, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.polylines(vis, contour, True, PALETTE[int(labels[i]) % len(PALETTE)], 2)

    # 框 + 标签
    bboxes = pred.bboxes.cpu().numpy()
    for i in np.where(keep)[0]:
        x1, y1, x2, y2 = bboxes[i].astype(int)
        cls = int(labels[i])
        color = PALETTE[cls % len(PALETTE)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
        text = f"{CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else cls} {scores[i]:.2f}"
        cv2.putText(vis, text, (x1, max(16, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, text, (x1, max(16, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="../visualization/rtmdet-ins-tiny")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config.fromfile(args.config)
    model = init_detector(args.config, args.checkpoint, device="cuda:0")

    img_files = sorted(p for p in Path(args.images).iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    print(f"共 {len(img_files)} 张图, 输出到 {out_dir}")
    for i, f in enumerate(img_files):
        result = inference_detector(model, str(f))
        img = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_COLOR)
        vis = draw_result(img, result, args.conf)
        cv2.imencode(f.suffix, vis)[1].tofile(str(out_dir / f.name))
        if (i + 1) % 20 == 0:
            print(f"  已完成 {i + 1}/{len(img_files)}")
    print("完成！")


if __name__ == "__main__":
    main()
