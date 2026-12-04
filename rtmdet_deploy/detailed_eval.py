# -*- coding: utf-8 -*-
"""
详细指标评估：All / maize / weed 三行的 P、R、mask mAP50、mask mAP50-95
====================================================================
口径与 comparison_table 完全一致:
  - AP: pycocotools COCOeval(iouType=segm)
  - P/R: conf>=0.25 且 mask IoU>=0.5 贪心一对一匹配(各类别内部)
用法:
    python detailed_eval.py --gt test_coco.json --dets xxx.json --out xxx_detailed.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_util

CONF = 0.25
IOU_THR = 0.5


def map_dets(gt, dets):
    """兼容 ultralytics 导出（自带索引 image_id）: 按 file_name 重映射。"""
    name2id = {im["file_name"]: im["id"] for im in gt.imgs.values()}
    out = []
    for d in dets:
        fn = d.get("file_name", "")
        if fn:
            if fn in name2id:
                d["image_id"] = name2id[fn]
                out.append(d)
        else:
            out.append(d)
    return out


def ap_metrics(gt, dt, cat_ids=None):
    ev = COCOeval(gt, dt, iouType="segm")
    if cat_ids:
        ev.params.catIds = cat_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"P": None, "R": None,
            "AP50": float(ev.stats[1]), "AP50_95": float(ev.stats[0])}


def pr_metrics(gt, dets, cat_id=None):
    """conf=0.25, IoU>=0.5 贪心一对一匹配; cat_id=None 时跨类别(All)。"""
    tp = fp = 0
    gt_total = 0
    by_img = {}
    for d in dets:
        if d["score"] >= CONF and (cat_id is None or d["category_id"] == cat_id):
            by_img.setdefault(d["image_id"], []).append(d)
    for img_id in gt.getImgIds():
        ann_ids = gt.getAnnIds(imgIds=img_id,
                               catIds=[cat_id] if cat_id is not None else gt.getCatIds(),
                               iscrowd=False)
        gt_anns = gt.loadAnns(ann_ids)
        gt_total += len(gt_anns)
        img_dets = sorted(by_img.get(img_id, []), key=lambda x: -x["score"])
        if not img_dets:
            continue
        gt_rles = [mask_util.encode(np.asfortranarray(gt.annToMask(a).astype(np.uint8)))
                   for a in gt_anns]
        gt_used = [False] * len(gt_rles)
        for d in img_dets:
            if gt_rles:
                ious = mask_util.iou([d["segmentation"]], gt_rles,
                                     [0] * len(gt_rles)).reshape(-1)
            else:
                ious = np.array([])
            best, best_iou = -1, IOU_THR
            for gi in range(len(gt_rles)):
                if not gt_used[gi] and ious[gi] > best_iou:
                    best, best_iou = gi, float(ious[gi])
            if best >= 0:
                gt_used[best] = True
                tp += 1
            else:
                fp += 1
    P = tp / max(1, tp + fp)
    R = tp / max(1, gt_total)
    return {"P": P, "R": R, "TP": tp, "FP": fp, "GT": gt_total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--dets", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gt = COCO(args.gt)
    dets = map_dets(gt, json.loads(Path(args.dets).read_text()))
    dt = gt.loadRes(dets)

    result = {}
    result["all"] = {**ap_metrics(gt, dt), **pr_metrics(gt, dets, None)}
    for c in sorted(gt.getCatIds()):
        name = gt.loadCats(c)[0]["name"]
        result[name] = {**ap_metrics(gt, dt, [c]), **pr_metrics(gt, dets, c)}

    for k, v in result.items():
        print("{:>6}: P={:.4f} R={:.4f} mAP50={:.4f} mAP50-95={:.4f} (TP {} FP {} GT {})".format(
            k, v["P"], v["R"], v["AP50"], v["AP50_95"], v["TP"], v["FP"], v["GT"]))

    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("已保存:", args.out)


if __name__ == "__main__":
    main()
