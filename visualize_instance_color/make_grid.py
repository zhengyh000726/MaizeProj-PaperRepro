# -*- coding: utf-8 -*-
"""Build the 6-panel horizontal comparison grid from the instance-coloured
visualisations, keeping the exact panel order and layout of the original grid.

    cd /home/zhengyuhan/MaizeProj
    /data3/zhengyuhan/conda/envs/rtmdet/bin/python \
        visualize_instance_color/make_grid.py --root visualization/instance_color
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

PANELS = ["GT", "fuse(Ours)", "yolo26n-seg", "yolov8n-seg",
          "yolo11n-seg", "rtmdet-ins-tiny"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_BAR = 28
PANEL_H = 480


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="visualization/instance_color")
    ap.add_argument("--max-images", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    grid = root / "_comparison_grid"
    grid.mkdir(parents=True, exist_ok=True)
    ref = root / PANELS[0]
    imgs = sorted(p for p in ref.iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.max_images > 0:
        imgs = imgs[:args.max_images]
    print(f"grid panels={PANELS}  images={len(imgs)}  -> {grid}", flush=True)

    for i, f in enumerate(imgs):
        panels = []
        for name in PANELS:
            p = root / name / f.name
            panels.append((name, Image.open(p).convert("RGB") if p.exists() else None))
        valid = [im for _, im in panels if im is not None]
        if not valid:
            continue
        tw, th = valid[0].size
        scale = PANEL_H / th
        tw2, th2 = int(tw * scale), PANEL_H
        canvas = Image.new("RGB", (tw2 * len(panels), th2 + LABEL_BAR), "white")
        draw = ImageDraw.Draw(canvas)
        for j, (name, im) in enumerate(panels):
            x0 = j * tw2
            if im is not None:
                canvas.paste(im.resize((tw2, th2)), (x0, LABEL_BAR))
            else:
                draw.rectangle([x0, LABEL_BAR, x0 + tw2 - 1, LABEL_BAR + th2 - 1],
                               fill=(220, 220, 220))
            draw.text((x0 + 8, 6), name, fill=(0, 0, 0))
        canvas.save(grid / f.name, quality=95)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(imgs)}", flush=True)
    print("grid done", flush=True)


if __name__ == "__main__":
    main()
