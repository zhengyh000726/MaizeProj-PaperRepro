# -*- coding: utf-8 -*-
"""
YOLO-seg 基线评估（与 RTMDet 完全同一口径）
==========================================
流程: ultralytics 推理导出 COCO 格式 predictions.json
      -> 按 file_name 重映射 image_id 到本数据集 GT
      -> pycocotools COCOeval 算 mask mAP50-95 / mAP50 / AR@100
      -> conf=0.25、IoU>=0.5 贪心匹配算 P / R
与 eval_pr_rtmdet.py 使用同一份 GT、同一套 pycocotools 代码, 保证可比。

用法:
    python eval_yolo_coco.py --weights best.pt \
        --gt datasets/maize/annotations/test_coco.json \
        --data runs/test_eval/811/data/test.yaml \
        --out runs/unified_eval/yolov8n-seg.json --name yolov8n-seg
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_util


def run_cocoeval(coco_gt, dets, iou_type="segm"):
    if not dets:
        return {"mAP50-95": 0.0, "mAP50": 0.0, "AR100": 0.0}
    dt = coco_gt.loadRes(dets)
    ev = COCOeval(coco_gt, dt, iouType=iou_type)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"mAP50-95": float(ev.stats[0]),
            "mAP50": float(ev.stats[1]),
            "AR100": float(ev.stats[8])}


def count_tp_fp_fn(coco_gt, dets, iou_thr=0.5):
    tp = fp = 0
    gt_total = 0
    cats = coco_gt.getCatIds()
    by_img = {}
    for d in dets:
        by_img.setdefault(d["image_id"], []).append(d)
    for img_id in coco_gt.getImgIds():
        gt_anns = coco_gt.loadAnns(
            coco_gt.getAnnIds(imgIds=img_id, catIds=cats, iscrowd=False))
        gt_total += len(gt_anns)
        img_dets = sorted(by_img.get(img_id, []), key=lambda x: -x["score"])
        if not img_dets:
            continue
        gt_rles = [mask_util.encode(np.asfortranarray(coco_gt.annToMask(a).astype(np.uint8)))
                   for a in gt_anns]
        gt_used = [False] * len(gt_rles)
        for d in img_dets:
            if gt_rles:
                ious = mask_util.iou([d["segmentation"]], gt_rles,
                                     [0] * len(gt_rles)).reshape(-1)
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
    ap.add_argument("--weights", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--data", required=True, help="ultralytics 数据集 yaml（指向测试集）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workdir", default="/tmp/unified_json")
    args = ap.parse_args()

    from ultralytics import YOLO

    coco_gt = COCO(args.gt)
    name2id = {im["file_name"]: im["id"] for im in coco_gt.imgs.values()}

    model = YOLO(args.weights)
    n_params = sum(p.numel() for p in model.model.parameters()) / 1e6

    res = model.val(data=args.data, split="val", imgsz=args.imgsz,
                    plots=False, verbose=False, save_json=True,
                    project=args.workdir, name=args.name, exist_ok=True)

    pred_json = Path(args.workdir) / args.name / "predictions.json"
    dets = json.loads(pred_json.read_text())
    mapped = []
    for d in dets:
        fn = d.get("file_name", "")
        if fn in name2id:
            d["image_id"] = name2id[fn]
            mapped.append(d)
    print("预测 {} 条, 成功映射 {}".format(len(dets), len(mapped)))

    full = run_cocoeval(coco_gt, mapped)
    kept = [d for d in mapped if d["score"] >= args.conf]
    tp, fp, gt_total = count_tp_fp_fn(coco_gt, kept, 0.5)
    P = tp / max(1, tp + fp)
    R = tp / max(1, gt_total)

    print("{}: mAP50-95={:.4f} mAP50={:.4f} AR100={:.4f} P={:.4f} R={:.4f} params={:.3f}M "
          "(ultralytics 内部 seg.map={:.4f})".format(
              args.name, full["mAP50-95"], full["mAP50"], full["AR100"], P, R,
              n_params, float(res.seg.map)))

    out = {"name": args.name, "params_M": round(n_params, 3),
           "mAP50-95": full["mAP50-95"], "mAP50": full["mAP50"],
           "AR100": full["AR100"], "P_conf": P, "R_conf": R,
           "conf": args.conf, "TP": tp, "FP": fp, "GT": gt_total,
           "ultralytics_seg_map": float(res.seg.map)}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("结果已保存:", args.out)


if __name__ == "__main__":
    main()
