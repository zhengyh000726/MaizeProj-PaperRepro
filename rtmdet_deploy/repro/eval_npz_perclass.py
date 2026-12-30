# -*- coding: utf-8 -*-
"""通用：把 ultra_inject 格式的 preds npz 送入同一 SegmentationValidator 指标链，
输出含 box/mask 的 all 与逐类 (maize/weed) 指标。

与 box_perclass.py / perclass_s*.json 结构完全一致，供 aggregate_full_metrics.py 汇总。
用于 YOLOv5n-seg（官方 v7.0 权重在画布上推理导出）。
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ultra_inject as U  # noqa: E402


def report_both(v, out, tag):
    v.metrics.process()
    box, seg = v.metrics.box, v.metrics.seg

    def per_class(m):
        d = {}
        if getattr(m, "ap_class_index", None) is not None:
            for i, c in enumerate(m.ap_class_index):
                d[U.NAMES[int(c)]] = dict(
                    P=float(m.p[i]), R=float(m.r[i]),
                    mAP50=float(m.ap50[i]), mAP50_95=float(m.ap[i]))
        return d

    res = dict(
        model=tag, n_images=v.seen,
        box_all=dict(P=float(box.mp), R=float(box.mr),
                     mAP50=float(box.map50), mAP50_95=float(box.map)),
        mask_all=dict(P=float(seg.mp), R=float(seg.mr),
                      mAP50=float(seg.map50), mAP50_95=float(seg.map)),
        per_class_box=per_class(box),
        per_class_mask=per_class(seg),
        protocol="ultralytics SegmentationValidator+SegmentMetrics (conf=0.001, iou=0.7, max_det=300, imgsz=640, rect=True)",
    )
    Path(out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("RESULT %s box_maize=%s box_weed=%s" % (
        tag, res["per_class_box"].get("maize"), res["per_class_box"].get("weed")), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    ns = type("NS", (), dict(data=args.data, batch=args.batch, rect=True, native_grid=False))()
    U.report = report_both
    v = U.build_validator(ns)
    U.m_eval_with_preds(v, U.load_npz_preds(args.preds), args.out, args.tag)


if __name__ == "__main__":
    main()
