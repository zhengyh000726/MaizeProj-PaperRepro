#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单独导出 YOLOv5n-seg 的官方 PR 曲线点。

必须放在 rtmdet_deploy/repro/ 下运行，且不能把项目根插入 sys.path：
既有 6 模型表中 v5 的指标来自 ultra_inject + eval_npz_perclass 链，
该链加载的是 /home/zhengyuhan/YOLO26/ultralytics (8.4.26)，
而另外 5 个模型走项目源码 ultralytics 8.4.189 的 model.val()。
两版 ap_per_class 的 prec_values 都有，但个别掩码匹配细节不同，
分进程导出才能与既有表格逐项对齐。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # rtmdet_deploy/repro
DEPLOY = HERE.parent                            # rtmdet_deploy
ROOT = DEPLOY.parent                            # MaizeProj（仅用于拼路径，不入 sys.path）
if str(DEPLOY) not in sys.path:
    sys.path.insert(0, str(DEPLOY))

import ultra_inject as U  # noqa: E402

DATA = str(ROOT / "runs/test_eval/new_models/data/test.yaml")
V5_NPZ_TPL = str(ROOT / "rtmdet_deploy/repro/v5_preds_s{seed}.npz")


def grab(metrics):
    out = {}
    for task, m in (("box", metrics.box), ("mask", metrics.seg)):
        out[task] = dict(
            px=np.asarray(m.px, dtype=float).tolist(),
            prec_values=np.asarray(m.prec_values, dtype=float).tolist(),
            ap=np.asarray(m.all_ap, dtype=float).tolist(),
            ap_class_index=[int(c) for c in np.asarray(m.ap_class_index)],
            P=[float(x) for x in m.p],
            R=[float(x) for x in m.r],
            f1=[float(x) for x in m.f1],
            map50=float(m.map50),
            map=float(m.map),
        )
    return out


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--out", required=True)
    ap_.add_argument("--preds", default=str(V5_NPZ_TPL.format(seed="42")))
    args = ap_.parse_args()

    import ultralytics
    print("v5 chain ultralytics: %s @ %s" % (ultralytics.__version__, ultralytics.__file__),
          flush=True)

    store = {}

    def report(v, out, tag):
        v.metrics.process()
        store["YOLOv5n-seg"] = grab(v.metrics)

    U.report = report
    ns = type("NS", (), dict(data=DATA, batch=16, rect=True, native_grid=False))()
    v = U.build_validator(ns)
    U.m_eval_with_preds(v, U.load_npz_preds(str(args.preds)), "/dev/null", "YOLOv5n-seg")

    d = store["YOLOv5n-seg"]
    print("[YOLOv5n-seg] box AP50=%.2f | mask AP50=%.2f | mask AP50 by class %s" % (
        d["box"]["map50"] * 100, d["mask"]["map50"] * 100,
        [round(x * 100, 2) for x in np.asarray(d["mask"]["ap"])[:, 0]]), flush=True)
    Path(args.out).write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
    print("SAVED %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
