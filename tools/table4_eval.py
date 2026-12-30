# -*- coding: utf-8 -*-
import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_util


def map_dets(gt, dets):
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


def coco_ap(gt, dt, iou_type="segm", cat_ids=None):
    ev = COCOeval(gt, dt, iouType=iou_type)
    if cat_ids:
        ev.params.catIds = cat_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return float(ev.stats[1]), float(ev.stats[0])  # AP50, AP50-95


def best_f1_pr(gt, dets, cat_id):
    by_img = {}
    for d in dets:
        if d["category_id"] == cat_id:
            by_img.setdefault(d["image_id"], []).append(d)
    matched = []   # (score, is_tp)
    gt_total = 0
    for img_id in gt.getImgIds():
        gt_anns = gt.loadAnns(gt.getAnnIds(imgIds=img_id, catIds=[cat_id], iscrowd=False))
        gt_total += len(gt_anns)
        img_dets = sorted(by_img.get(img_id, []), key=lambda x: -x["score"])
        if not img_dets:
            continue
        gt_rles = [mask_util.encode(np.asfortranarray(gt.annToMask(a).astype(np.uint8)))
                   for a in gt_anns]
        gt_used = [False] * len(gt_rles)
        for d in img_dets:
            is_tp = False
            if gt_rles:
                ious = mask_util.iou([d["segmentation"]], gt_rles,
                                     [0] * len(gt_rles)).reshape(-1)
                best, best_iou = -1, 0.5
                for gi in range(len(gt_rles)):
                    if not gt_used[gi] and ious[gi] > best_iou:
                        best, best_iou = gi, float(ious[gi])
                if best >= 0:
                    gt_used[best] = True
                    is_tp = True
            matched.append((d["score"], is_tp))

    if gt_total == 0 or not matched:
        return {"P": 0.0, "R": 0.0, "F1": 0.0, "conf": 0.0}

    scores = np.array([s for s, _ in matched])
    tps = np.array([1.0 if t else 0.0 for _, t in matched])
    order = np.argsort(-scores)
    scores, tps = scores[order], tps[order]
    uniq = np.unique(scores)[::-1]
    best = (0.0, 0.0, 0.0, 0.0)
    for t in uniq:
        keep = scores >= t
        tp = tps[keep].sum()
        fp = keep.sum() - tp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / gt_total if gt_total > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if f1 > best[0]:
            best = (f1, p, r, float(t))
    return {"P": best[1], "R": best[2], "F1": best[0], "conf": best[3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--dets", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gt = COCO(args.gt)
    dets = map_dets(gt, json.loads(Path(args.dets).read_text()))
    dt = gt.loadRes(dets)
    cats = gt.getCatIds()

    out = {"n_dets": len(dets)}
    mask50, mask = coco_ap(gt, dt, "segm")
    out["mask_all"] = {"AP50": mask50, "AP50_95": mask}
    box50, box = coco_ap(gt, dt, "bbox")
    out["box_all"] = {"AP50": box50, "AP50_95": box}
    for c in cats:
        name = gt.loadCats(c)[0]["name"]
        a50, a = coco_ap(gt, dt, "segm", [c])
        out["mask_" + name] = {"AP50": a50, "AP50_95": a}
        out[name + "_bestF1"] = best_f1_pr(gt, dets, c)

    ps = [out[n + "_bestF1"]["P"] for n in ("maize", "weed")]
    rs = [out[n + "_bestF1"]["R"] for n in ("maize", "weed")]
    out["all_bestF1"] = {"P": float(np.mean(ps)), "R": float(np.mean(rs))}

    for k, v in out.items():
        print(k, json.dumps(v) if isinstance(v, dict) else v)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("已保存:", args.out)


if __name__ == "__main__":
    main()
