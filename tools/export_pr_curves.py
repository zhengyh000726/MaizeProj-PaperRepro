#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ultralytics import YOLO  # noqa: E402

DATA = str(ROOT / "runs/test_eval/new_models/data/test.yaml")
OUT_TPL = ROOT / "visualization/pr_curves/data/pr_curves_s{seed}.json"

MODEL_TPL = [
    ("DAFE-YOLO",     "runs/maize811/LSKAwithC2PSCA_811_s{seed}/weights/best.pt"),
    ("YOLO26n-seg",   "runs/maize811/baseline_811_s{seed}/weights/best.pt"),
    ("YOLOv8n-seg",   "runs/contrast811/yolov8n-seg_811_s{seed}/weights/best.pt"),
    ("YOLO11n-seg",   "runs/contrast811/yolo11n-seg_811_s{seed}/weights/best.pt"),
    ("YOLOv5n-seg",   None),
    ("YOLOv12n-seg",  "runs/contrast811/yolo12n-seg_811_s{seed}/weights/best.pt"),
]
V5_NPZ_TPL = "tools/repro/v5_preds_s{seed}.npz"


def grab(metrics):
    out = {}
    for task, m in (("box", metrics.box), ("mask", metrics.seg)):
        px = np.asarray(m.px, dtype=float)
        pv = np.asarray(m.prec_values, dtype=float)
        ap = np.asarray(m.all_ap, dtype=float)
        idx = [int(c) for c in np.asarray(m.ap_class_index)]
        out[task] = dict(
            px=px.tolist(),
            prec_values=pv.tolist(),
            ap=ap.tolist(),
            ap_class_index=idx,
            P=[float(x) for x in m.p],
            R=[float(x) for x in m.r],
            f1=[float(x) for x in m.f1],
            map50=float(m.map50),
            map=float(m.map),
        )
    return out


def export_yolo(name, weight, device, store):
    m = YOLO(str(ROOT / weight))
    metrics = m.val(
        data=DATA, split="val", imgsz=640, batch=16, workers=8,
        conf=0.001, iou=0.7, max_det=300, plots=False, verbose=False,
        save_json=False, device=device,
    )
    store[name] = grab(metrics)
    d = store[name]
    print("[%s] box AP50=%.2f AP50-95=%.2f | mask AP50=%.2f AP50-95=%.2f | "
          "mask AP50 by class %s" % (
              name, d["box"]["map50"] * 100, d["box"]["map"] * 100,
              d["mask"]["map50"] * 100, d["mask"]["map"] * 100,
              [round(x * 100, 2) for x in np.asarray(d["mask"]["ap"])[:, 0]]), flush=True)


def export_v5(name, store, seed):
    import subprocess
    import tempfile
    script = ROOT / "tools/repro/export_pr_v5.py"
    npz = ROOT / V5_NPZ_TPL.format(seed=seed)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "v5.json"
        subprocess.run([sys.executable, str(script), "--out", str(tmp),
                        "--preds", str(npz)], cwd=str(ROOT), check=True)
        store.update(json.loads(tmp.read_text(encoding="utf-8")))
    d = store[name]
    print("[%s] box AP50=%.2f AP50-95=%.2f | mask AP50=%.2f AP50-95=%.2f | "
          "mask AP50 by class %s" % (
              name, d["box"]["map50"] * 100, d["box"]["map"] * 100,
              d["mask"]["map50"] * 100, d["mask"]["map"] * 100,
              [round(x * 100, 2) for x in np.asarray(d["mask"]["ap"])[:, 0]]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("--only", default="", help="只导出某个模型名")
    ap.add_argument("--seed", default="42,0,1", help="要导出的种子，逗号分隔")
    args = ap.parse_args()
    seeds = [s.strip() for s in args.seed.split(",") if s.strip()]

    for seed in seeds:
        OUT = Path(str(OUT_TPL).format(seed=seed))
        OUT.parent.mkdir(parents=True, exist_ok=True)
        store = {}
        print("########## SEED %s ##########" % seed, flush=True)
        for name, tpl in MODEL_TPL:
            if args.only and args.only != name:
                continue
            weight = tpl.format(seed=seed) if tpl else None
            print("=== %s ===" % name, flush=True)
            if weight is None:
                export_v5(name, store, seed)
            else:
                export_yolo(name, weight, args.device, store)

        payload = dict(
            meta=dict(
                seed=seed, split="test", n_images=89,
                protocol="Ultralytics SegmentationValidator / SegmentMetrics, "
                         "conf=0.001, iou=0.7, max_det=300, imgsz=640, batch=16, AP50 at IoU=0.50",
                note="prec_values is the 1000-point monotone precision envelope from official ap_per_class; "
                     "row order follows ap_class_index (0=maize, 1=weed); "
                     "All curve = mean of the two class curves.",
                models=list(store.keys()),
            ),
            models=store,
        )
        OUT.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        print("SAVED %s (%.1f KB, %d models)" % (
            OUT, OUT.stat().st_size / 1024, len(store)), flush=True)


if __name__ == "__main__":
    main()
