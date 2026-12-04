# -*- coding: utf-8 -*-
"""
单类(per-class) mask AP 评估：从 COCO 格式预测 json 计算
========================================================
输出每个类别的 mask AP50-95 / AP50（pycocotools COCOeval，catIds 过滤），
与 comparison_table 同口径。

用法:
    python perclass_eval.py --gt datasets/maize/annotations/test_coco.json \
        --dets runs/unified_eval/rtmdet_dets.json \
        --out runs/unified_eval/rtmdet_perclass.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--dets", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gt = COCO(args.gt)
    dets = json.loads(Path(args.dets).read_text())

    # 兼容 ultralytics 导出（自带 image_id 索引）：按 file_name 重映射
    mapped = []
    for d in dets:
        fn = d.get("file_name", "")
        if fn:
            if fn in {im["file_name"]: im["id"] for im in gt.imgs.values()}:
                d["image_id"] = {im["file_name"]: im["id"] for im in gt.imgs.values()}[fn]
                mapped.append(d)
        else:
            mapped.append(d)
    if not mapped:
        raise SystemExit("没有任何预测能映射到 GT")

    dt = gt.loadRes(mapped)
    cat_info = {}
    for c in sorted(gt.getCatIds()):
        ev = COCOeval(gt, dt, iouType="segm")
        ev.params.catIds = [c]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        name = gt.loadCats(c)[0]["name"]
        cat_info[name] = {"id": c,
                          "AP50-95": float(ev.stats[0]),
                          "AP50": float(ev.stats[1])}
        print("{} (id={}): mask AP50-95={:.4f} AP50={:.4f}".format(
            name, c, ev.stats[0], ev.stats[1]))

    Path(args.out).write_text(json.dumps(cat_info, indent=2), encoding="utf-8")
    print("已保存:", args.out)


if __name__ == "__main__":
    main()
