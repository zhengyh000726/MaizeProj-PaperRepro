# -*- coding: utf-8 -*-
"""
YOLO 分割标签 -> COCO 实例分割标注 转换脚本
============================================
将 maize 数据集(train/valid/test, images+labels YOLO 多边形格式)转换为
COCO json, 供 RTMDet-Ins(mmdetection) 训练/评估使用。

用法:
    python yolo2coco.py --root datasets/maize --out annotations
生成的文件: annotations/train_coco.json / valid_coco.json / test_coco.json
类别 id 按字母顺序从 1 开始: maize=1, weed=2
"""

import argparse
import json
from pathlib import Path

from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def polygon_area(pts):
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def convert_split(images_dir: Path, labels_dir: Path, out_json: Path):
    images, annotations = [], []
    ann_id = 1
    img_id = 1

    img_files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    for f in img_files:
        with Image.open(f) as im:
            w, h = im.size
        images.append({"id": img_id, "file_name": f.name, "width": w, "height": h})

        label_file = labels_dir / (f.stem + ".txt")
        if label_file.exists():
            for line in label_file.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 9:  # seg 标签: class + >=4 组坐标
                    continue
                cls = int(float(parts[0]))
                pts = [float(v) for v in parts[1:]]
                poly = [pts[i] * w if i % 2 == 0 else pts[i] * h for i in range(len(pts))]
                # bbox = 多边形外接矩形
                xs = poly[0::2]
                ys = poly[1::2]
                bw, bh = max(xs) - min(xs), max(ys) - min(ys)
                area = polygon_area(list(zip(xs, ys)))
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls + 1,  # YOLO 从 0 起, COCO 从 1 起
                    "segmentation": [poly],
                    "bbox": [round(min(xs), 2), round(min(ys), 2), round(bw, 2), round(bh, 2)],
                    "area": round(area, 2),
                    "iscrowd": 0,
                })
                ann_id += 1
        img_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": "maize", "supercategory": "plant"},
            {"id": 2, "name": "weed", "supercategory": "plant"},
        ],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    n_maize = sum(1 for a in annotations if a["category_id"] == 1)
    n_weed = sum(1 for a in annotations if a["category_id"] == 2)
    print(f"{out_json.name}: {len(images)} 张图, {len(annotations)} 个实例 "
          f"(maize {n_maize} / weed {n_weed})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/maize", help="数据集根目录")
    ap.add_argument("--out", default=None, help="输出目录(默认 root/annotations)")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out) if args.out else root / "annotations"
    for split in ("train", "valid", "test"):
        convert_split(root / split / "images", root / split / "labels",
                      out / f"{split}_coco.json")


if __name__ == "__main__":
    main()
