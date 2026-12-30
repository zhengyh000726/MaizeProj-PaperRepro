# -*- coding: utf-8 -*-

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402

MODELS = [
    ("YOLOv8n-seg", "runs/contrast811/yolov8n-seg_811_s42/weights/best.pt"),
    ("YOLO11n-seg", "runs/contrast811/yolo11n-seg_811_s42/weights/best.pt"),
    ("YOLO26n-seg", "runs/maize811/baseline_811_s42/weights/best.pt"),
    ("Ours", "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt"),
]


def count(m):
    if isinstance(m, dict):
        return sum(count(v) for v in m.values() if hasattr(v, "parameters"))
    return sum(p.numel() for p in m.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tools/repro/compare_params_yolo.json")
    args = ap.parse_args()

    print(f"ultralytics = {ultralytics.__file__}")
    print(f"torch       = {torch.__version__}\n")

    rows = []
    for name, wrel in MODELS:
        net = YOLO(str(ROOT / wrel)).model.float().eval()
        head = net.model[-1]
        rec = {
            "name": name,
            "weight": wrel,
            "nc": int(getattr(net, "nc", -1)),
            "raw": count(net),
            "head": type(head).__name__,
            "end2end": bool(getattr(head, "end2end", False)),
        }
        b_one2one = count(getattr(head, "one2one", None) or {})
        b_one2many = count(getattr(head, "one2many", None) or {})
        rec["one2one"] = b_one2one
        rec["one2many"] = b_one2many

        nf = copy.deepcopy(net)
        nf.fuse()
        rec["fused"] = count(nf)
        hf = nf.model[-1]
        rec["fused_one2one"] = count(getattr(hf, "one2one", None) or {})
        rec["fused_one2many"] = count(getattr(hf, "one2many", None) or {})
        rec["drop_total"] = rec["raw"] - rec["fused"]
        rec["drop_branch"] = b_one2one + b_one2many - rec["fused_one2one"] - rec["fused_one2many"]
        rec["drop_bn"] = rec["drop_total"] - rec["drop_branch"]
        del nf, net

        rows.append(rec)
        print(f"[done] {name}")

    print("\n%-14s %12s %12s %10s %12s %10s" %
          ("model", "raw", "fused", "drop", "drop_branch", "drop_bn"))
    for r in rows:
        print("%-14s %12d %12d %10d %12d %10d" % (
            r["name"], r["raw"], r["fused"], r["drop_total"], r["drop_branch"], r["drop_bn"]))

    print("\n%-14s %10s %10s %8s %8s %8s" %
          ("model", "raw(M)", "fused(M)", "o2o", "o2m", "end2end"))
    for r in rows:
        print("%-14s %10.3f %10.3f %8d %8d %8s" % (
            r["name"], r["raw"] / 1e6, r["fused"] / 1e6,
            r["one2one"], r["one2many"], r["end2end"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"ultralytics": ultralytics.__file__,
                               "torch": torch.__version__, "models": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    print("CMP_DONE")


if __name__ == "__main__":
    main()
