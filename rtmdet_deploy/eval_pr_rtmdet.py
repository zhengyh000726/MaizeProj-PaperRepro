# -*- coding: utf-8 -*-
"""
RTMDet-Ins 在 maize 测试集上的评估脚本
=====================================
输出与 MaizeProj 的 comparison_811.csv 同口径的指标:
  mask mAP50-95 / mask mAP50 / AR@100(召回) / P(conf 阈值下精度) / R(召回)

用法(在 mmdetection 根目录, 环境已装 mmdet):
    python ../rtmdet_deploy/eval_pr_rtmdet.py \
        --config configs/rtmdet/rtmdet-ins-tiny_maize.py \
        --checkpoint runs/rtmdet-ins-tiny_maize/epoch_300.pth \
        --gt ../datasets/maize/annotations/test_coco.json \
        --images ../datasets/maize/test/images \
        --conf 0.25 --out ../rtmdet_deploy/rtmdet_test_result.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from mmdet.apis import init_detector, inference_detector
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_util

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def results_to_coco_dets(results, img_id, cat_offset=1):
    """mmdet 实例分割结果 -> COCO detections(RLE), 类别 id +1 对齐 GT 标注。"""
    pred = results.pred_instances
    scores = pred.scores.cpu().numpy()
    labels = pred.labels.cpu().numpy()
    masks = getattr(pred.masks, "tensor", pred.masks).cpu().numpy()  # (N, H, W) bool
    dets = []
    for i in range(len(scores)):
        rle = mask_util.encode(np.asfortranarray(masks[i].astype(np.uint8)))
        rle["counts"] = rle["counts"].decode("utf-8")
        dets.append({
            "image_id": img_id,
            "category_id": int(labels[i]) + cat_offset,
            "score": float(scores[i]),
            "segmentation": rle,
        })
    return dets


def run_cocoeval(coco_gt, dets, iou_type="segm"):
    """全量 COCO 评估, 返回 mAP50-95 / mAP50 / AR@100。"""
    if not dets:
        return {"mAP50-95": 0.0, "mAP50": 0.0, "AR100": 0.0}
    dt = coco_gt.loadRes(dets)
    ev = COCOeval(coco_gt, dt, iouType=iou_type)
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return {"mAP50-95": float(ev.stats[0]),
            "mAP50": float(ev.stats[1]),
            "AR100": float(ev.stats[8])}


def count_tp_fp_fn(coco_gt, dets, iou_thr=0.5):
    """在固定分数过滤后, 按 IoU>=iou_thr 贪心匹配统计 TP/FP/FN。"""
    tp = fp = 0
    gt_total = 0
    cats = coco_gt.getCatIds()
    for img_id in coco_gt.getImgIds():
        gt_anns = coco_gt.loadAnns(
            coco_gt.getAnnIds(imgIds=img_id, catIds=cats, iscrowd=False))
        gt_total += len(gt_anns)
        img_dets = sorted([d for d in dets if d["image_id"] == img_id],
                          key=lambda x: -x["score"])
        if not img_dets:
            continue
        gt_rles = [mask_util.encode(np.asfortranarray(coco_gt.annToMask(a).astype(np.uint8)))
                   for a in gt_anns]
        gt_used = [False] * len(gt_rles)
        for d in img_dets:
            if gt_rles:
                ious = mask_util.iou([d["segmentation"]], gt_rles, [0] * len(gt_rles)).reshape(-1)
            else:
                ious = np.array([])
            best, best_iou = -1, iou_thr
            for gi in range(len(gt_rles)):
                if not gt_used[gi] and ious[gi] > best_iou:
                    best, best_iou = gi, float(ious[gi])
            if best >= 0:
                gt_used[best] = True
                tp += 1
            else:
                fp += 1
    return tp, fp, gt_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gt", required=True, help="测试集 COCO 标注 json")
    ap.add_argument("--images", required=True, help="测试集图片目录")
    ap.add_argument("--conf", type=float, default=0.25, help="统计 P/R 用的置信度阈值")
    ap.add_argument("--out", default="rtmdet_test_result.json")
    args = ap.parse_args()

    coco_gt = COCO(args.gt)
    id_by_name = {im["file_name"]: im["id"] for im in coco_gt.imgs.values()}

    model = init_detector(args.config, args.checkpoint, device="cuda:0")

    img_files = sorted(p for p in Path(args.images).iterdir()
                       if p.suffix.lower() in IMG_EXTS)
    all_dets = []
    for i, f in enumerate(img_files):
        if f.name not in id_by_name:
            continue
        result = inference_detector(model, str(f))
        all_dets.extend(results_to_coco_dets(result, id_by_name[f.name]))
        if (i + 1) % 20 == 0:
            print(f"  已推理 {i + 1}/{len(img_files)}")

    print("\n===== 全量 COCO segm 评估 =====")
    full = run_cocoeval(coco_gt, all_dets)
    print(f"mask mAP50-95={full['mAP50-95']:.4f}  mAP50={full['mAP50']:.4f}  "
          f"AR@100={full['AR100']:.4f}")

    print(f"\n===== conf={args.conf} 阈值下的 P/R (IoU>=0.5) =====")
    kept = [d for d in all_dets if d["score"] >= args.conf]
    tp, fp, gt_total = count_tp_fp_fn(coco_gt, kept, iou_thr=0.5)
    P = tp / max(1, tp + fp)
    R = tp / max(1, gt_total)
    print(f"Precision={P:.4f}  Recall={R:.4f}  "
          f"(TP {tp} / FP {fp} / GT {gt_total})")

    result = {"mAP50-95": full["mAP50-95"], "mAP50": full["mAP50"],
              "AR100": full["AR100"], "P_conf": P, "R_conf": R,
              "conf": args.conf, "TP": tp, "FP": fp, "GT": gt_total}
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n结果已保存: {args.out}")


if __name__ == "__main__":
    main()
