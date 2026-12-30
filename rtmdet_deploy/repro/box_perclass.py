# -*- coding: utf-8 -*-
"""补算 RTMDet 三个种子的 box 单类指标 (maize / weed)。

复用 ultra_inject.py 的完全相同指标链:
  build_validator -> load_npz_preds -> m_eval_with_preds -> v.metrics.process()
只把 report() 换成同时导出 box / mask 的 per_class 结果, 不改动任何已有文件。
用于 mean±std 整合表 (5 模型 x 3 类 x box/mask)。
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ultra_inject as U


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
    root = HERE.parent.parent
    args = SimpleNamespace(data=str(root / "runs/test_eval/811/data/test.yaml"),
                           batch=16, rect=True, native_grid=False)
    U.report = report_both
    for s in ("42", "0", "1"):
        preds = HERE / ("s%s" % s) / ("preds_rtmdet_s%s.npz" % s)
        out = HERE / ("s%s" % s) / ("perclass_s%s.json" % s)
        v = U.build_validator(args)
        U.m_eval_with_preds(v, U.load_npz_preds(str(preds)), str(out),
                            "rtmdet-ins-tiny-s%s" % s)


if __name__ == "__main__":
    main()
