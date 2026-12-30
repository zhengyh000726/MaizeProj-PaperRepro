# -*- coding: utf-8 -*-
"""
Build the 7-panel comparison grids for the 6-model Grad-CAM heat maps.

Panel layout matches the original cam/ grids (3870x674 for 6 panels):
  - 645 px per panel = 640 px image + 5 px separator
  - 34 px black label bar on top, 640 px image below -> 674 px height
Original order kept for the four existing models; RTMDet-Ins-Tiny is replaced
by YOLOv5n-seg and YOLOv12n-seg, giving 7 panels (Input + 6 models).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

PANEL_W = 645
IMG_W = 640
BAR_H = 34
SEP = PANEL_W - IMG_W
ORDER = ["Ours", "YOLO26n-seg", "YOLOv8n-seg", "YOLO11n-seg",
         "YOLOv5n-seg", "YOLOv12n-seg"]
LABELS = ["Input"] + ORDER


def put_label(canvas, x, text):
    cv2.rectangle(canvas, (x, 0), (x + IMG_W - 1, BAR_H - 1), (0, 0, 0), -1)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    org = (x + (IMG_W - tw) // 2, BAR_H - (BAR_H - th) // 2 - 2)
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--gridname", required=True)
    args = ap.parse_args()

    root = Path(args.root)
    src = root / args.variant
    out = root / args.gridname
    out.mkdir(parents=True, exist_ok=True)
    img_dir = Path(args.images)
    imgs = sorted(p for p in img_dir.iterdir()
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})

    h = BAR_H + IMG_W
    w = PANEL_W * len(LABELS)
    made = 0
    for p in imgs:
        canvas = np.full((h, w, 3), 255, np.uint8)
        panels = [cv2.imread(str(p))]
        missing = False
        for name in ORDER:
            q = src / name / p.name
            im = cv2.imread(str(q))
            if im is None:
                print("[warn] missing", q, flush=True)
                missing = True
                break
            panels.append(im)
        if missing or len(panels) != len(LABELS):
            continue
        for i, (lab, im) in enumerate(zip(LABELS, panels)):
            x = i * PANEL_W
            if im.shape[:2] != (IMG_W, IMG_W):
                im = cv2.resize(im, (IMG_W, IMG_W))
            canvas[BAR_H:BAR_H + IMG_W, x:x + IMG_W] = im
            put_label(canvas, x, lab)
            cv2.rectangle(canvas, (x + IMG_W, 0), (x + PANEL_W - 1, h - 1),
                          (255, 255, 255), -1)
        cv2.imwrite(str(out / p.name), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        made += 1
    print("GRID6_DONE", args.gridname, "images", made, "size", w, h, flush=True)


if __name__ == "__main__":
    main()
