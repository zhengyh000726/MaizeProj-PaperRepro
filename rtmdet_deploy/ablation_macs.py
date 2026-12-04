# -*- coding: utf-8 -*-
"""
消融四配置的 fused 口径算力（与 fused Params 配套）
==================================================
输出：raw params / fused params / MACs(raw) / MACs(fused) / GFLOPs(fused)

fused 定义与主表一致：Conv/BN 折叠 + 删除推理未使用的 one2one 分支。
fuse() 由 ultralytics 自带实现（训练仓库 ~/MaizeProj/ultralytics 会删分支）。

用法：
  cd ~/MaizeProj
  python rtmdet_deploy/ablation_macs.py --out rtmdet_deploy/repro/ablation_macs.json
"""
import argparse
import copy
import json
from pathlib import Path

import sys

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
from ultralytics import YOLO

IMGSZ = 640
RUNS = [
    ("Baseline", "runs/maize811/baseline_811_s42/weights/best.pt"),
    ("+PGSA-SPPF", "runs/maize811/LSKA_811_s42/weights/best.pt"),
    ("+C2PSCA", "runs/maize811/C2PSCA_811_s42/weights/best.pt"),
    ("+PGSA-SPPF+C2PSCA", "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt"),
]


def manual_macs(net):
    acc = []

    def mk(m):
        def hook(mod, inp, out):
            o = out[0] if isinstance(out, (list, tuple)) else out
            if not torch.is_tensor(o):
                return
            kh, kw = mod.kernel_size
            acc.append(o.shape[1] * o.shape[2] * o.shape[3]
                       * (mod.in_channels // mod.groups) * kh * kw / mod.groups)
        return hook

    hooks = [m.register_forward_hook(mk(m)) for m in net.modules()
             if isinstance(m, nn.Conv2d)]
    with torch.inference_mode():
        net(torch.zeros(1, 3, IMGSZ, IMGSZ))
    for h in hooks:
        h.remove()
    return sum(acc) / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    print(f"{'config':<20}{'p_raw':>9}{'p_fused':>10}{'MACs_raw':>10}"
          f"{'MACs_fused':>11}{'GFLOPs_f':>10}", flush=True)
    for name, wrel in RUNS:
        p = Path(ROOT) / wrel
        if not p.exists():
            print(f"[skip] {name}: {p}")
            continue
        net = YOLO(str(p)).model.float().eval()
        p_raw = sum(x.numel() for x in net.parameters())
        macs_raw = manual_macs(net)
        fz = copy.deepcopy(net).fuse()
        p_fz = sum(x.numel() for x in fz.parameters())
        macs_fz = manual_macs(fz)
        print(f"{name:<20}{p_raw/1e6:>9.4f}{p_fz/1e6:>10.4f}"
              f"{macs_raw:>10.4f}{macs_fz:>11.4f}{macs_fz*2:>10.3f}", flush=True)
        rows.append(dict(config=name, params_raw=p_raw, params_fused=p_fz,
                         macs_raw_G=macs_raw, macs_fused_G=macs_fz,
                         gflops_fused=macs_fz * 2))
        del net, fz

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DONE", args.out)


if __name__ == "__main__":
    main()
