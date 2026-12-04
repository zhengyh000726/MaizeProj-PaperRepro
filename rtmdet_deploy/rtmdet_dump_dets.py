# -*- coding: utf-8 -*-
"""RTMDet-Ins 推理导出 COCO 预测（含 bbox + segmentation），供 Table4 口径评估。"""
import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools import mask as mask_util

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from mmdet.apis import init_detector, inference_detector

    coco_gt = COCO(args.gt)
    id_by_name = {im["file_name"]: im["id"] for im in coco_gt.imgs.values()}

    model = init_detector(args.config, args.checkpoint, device="cuda:0")
    img_files = sorted(p for p in Path(args.images).iterdir()
                       if p.suffix.lower() in IMG_EXTS)
    dets = []
    for i, f in enumerate(img_files):
        if f.name not in id_by_name:
            continue
        result = inference_detector(model, str(f))
        pred = result.pred_instances
        scores = pred.scores.cpu().numpy()
        labels = pred.labels.cpu().numpy()
        masks = getattr(pred.masks, "tensor", pred.masks).cpu().numpy()
        bboxes = pred.bboxes.cpu().numpy()
        H, W = masks.shape[1], masks.shape[2]
        for j in range(len(scores)):
            m = masks[j].astype(np.uint8)
            rle = mask_util.encode(np.asfortranarray(m))
            rle["counts"] = rle["counts"].decode("utf-8")
            x1, y1, x2, y2 = bboxes[j]
            x1 = max(0, min(x1, W)); x2 = max(0, min(x2, W))
            y1 = max(0, min(y1, H)); y2 = max(0, min(y2, H))
            dets.append({
                "image_id": id_by_name[f.name],
                "file_name": f.name,
                "category_id": int(labels[j]) + 1,
                "score": float(scores[j]),
                "segmentation": rle,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            })
        if (i + 1) % 20 == 0:
            print("已推理 {}/{}".format(i + 1, len(img_files)))

    Path(args.out).write_text(json.dumps(dets), encoding="utf-8")
    print("预测 {} 条, 已保存 {}".format(len(dets), args.out))


if __name__ == "__main__":
    main()
