# -*- coding: utf-8 -*-
"""
消融实验四模型参数量实测（Baseline / +PGSA-SPPF / +C2PSCA / +PGSA-SPPF+C2PSCA）
=================================================================================
加载各实验训练产出的 best.pt，统计两种口径：

  raw   : 训练结构参数量（Conv/BN 未融合，含 one2one + one2many 两个分支）
  fused : Conv/BN 折叠 + 删除未使用的 one2one 分支 —— 即 ultralytics 官方文档口径
          （YOLO26n-seg 官方 2.7M 就是这一口径；本脚本实测 Baseline = 2.704M，逐一吻合）

注意：不要再 "fused 减去 one2many" —— fuse() 删的是 one2one，one2many 是部署时保留的那一支。

附带：640x640 的 MACs/GFLOPs（逐 Conv2d、按 groups 折算 depthwise），raw 与 fused 各测一遍。

用法（必须让 ultralytics 解析到训练仓库 ~/MaizeProj）：
    cd ~/MaizeProj
    PYTHONPATH=/home/zhengyuhan/MaizeProj \
        ~/miniconda3/envs/yolo26/bin/python rtmdet_deploy/ablation_params.py \
        --out rtmdet_deploy/repro/ablation_params.json
"""

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402

MODELS = [
    ("Baseline", "runs/maize811/baseline_811_s42/weights/best.pt", "SPPF + C2PSA"),
    ("+PGSA-SPPF", "runs/maize811/LSKA_811_s42/weights/best.pt", "layer9 SPPF -> PGSA_SPPF (strip_k=7)"),
    ("+C2PSCA", "runs/maize811/C2PSCA_811_s42/weights/best.pt", "layer10 C2PSA -> C2PSCA"),
    ("+PGSA-SPPF+C2PSCA", "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt", "both (Ours)"),
]

IMGSZ = 640


def count(m):
    """统计参数量；模块或 dict[str, Module] 都支持。"""
    if isinstance(m, dict):
        return sum(count(v) for v in m.values() if hasattr(v, "parameters"))
    return sum(p.numel() for p in m.parameters())


def macs_cpu(net, imgsz=IMGSZ):
    """逐 Conv2d 统计 MACs，按 groups 正确折算 depthwise。"""
    acc = []

    def mk(mod):
        def hook(m, inp, out):
            o = out[0] if isinstance(out, (list, tuple)) else out
            if not torch.is_tensor(o):
                return
            kh, kw = m.kernel_size
            acc.append(o.shape[1] * o.shape[2] * o.shape[3]
                       * (m.in_channels // m.groups) * kh * kw / m.groups)
        return hook

    m = net.float().eval()
    hooks = [mod.register_forward_hook(mk(mod)) for mod in m.modules()
             if isinstance(mod, nn.Conv2d)]
    with torch.inference_mode():
        m(torch.zeros(1, 3, imgsz, imgsz))
    for h in hooks:
        h.remove()
    return sum(acc) / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rtmdet_deploy/repro/ablation_params.json")
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    args = ap.parse_args()

    print(f"ultralytics = {ultralytics.__file__}")
    print(f"torch = {torch.__version__}\n")

    rows = []
    for name, wrel, note in MODELS:
        net = YOLO(str(ROOT / wrel)).model.float().eval()
        rec = {"name": name, "weight": wrel, "note": note}

        rec["raw"] = count(net)
        rec["layers"] = {i: (type(m).__name__, count(m)) for i, m in enumerate(net.model)}
        rec["macs_raw_G"] = round(macs_cpu(copy.deepcopy(net), args.imgsz), 3)

        head = net.model[-1]
        rec["head"] = type(head).__name__
        rec["end2end"] = bool(getattr(head, "end2end", False))

        nf = copy.deepcopy(net)
        nf.fuse()
        rec["fused"] = count(nf)
        rec["macs_fused_G"] = round(macs_cpu(nf, args.imgsz), 3)
        hf = nf.model[-1]
        rec["branch_kept"] = count(getattr(hf, "one2many", None) or {})
        rec["branch_dropped"] = rec["raw"] - rec["fused"]
        del nf, net

        rows.append(rec)
        print(f"[done] {name}")

    print("\n%-20s %12s %12s %12s %12s %10s"
          % ("model", "raw(M)", "fused(M)", "MACs_raw(G)", "MACs_fuse(G)", "GFLOPs_f"))
    for r in rows:
        print("%-20s %12.4f %12.4f %12.3f %12.3f %10.3f" % (
            r["name"], r["raw"] / 1e6, r["fused"] / 1e6,
            r["macs_raw_G"], r["macs_fused_G"], r["macs_fused_G"] * 2))

    base = rows[0]
    print("\n%-20s %12s %12s %12s %12s" % ("model", "d_raw(M)", "d_fused(M)", "d_MACs_f(G)", "d_percent"))
    for r in rows:
        d_raw = (r["raw"] - base["raw"]) / 1e6
        d_fus = (r["fused"] - base["fused"]) / 1e6
        d_mac = r["macs_fused_G"] - base["macs_fused_G"]
        pct = (r["raw"] - base["raw"]) / base["raw"] * 100
        print("%-20s %+12.4f %+12.4f %+12.3f %+11.2f%%" % (r["name"], d_raw, d_fus, d_mac, pct))

    print("\n=== 逐层参数量差异（按层索引对比 Baseline）===")
    bl = base["layers"]
    for r in rows[1:]:
        print(f"\n[{r['name']}]")
        hit = False
        for i, (cls, n) in r["layers"].items():
            bcls, bn = bl.get(i, ("-", 0))
            if n != bn:
                hit = True
                print("  layer %-2d %-16s -> %-16s %9d -> %9d  (%+d)"
                      % (i, bcls, cls, bn, n, n - bn))
        if not hit:
            print("  (无差异)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "ultralytics": ultralytics.__file__,
        "torch": torch.__version__,
        "imgsz": args.imgsz,
        "models": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    print("ABL_DONE")


if __name__ == "__main__":
    main()
