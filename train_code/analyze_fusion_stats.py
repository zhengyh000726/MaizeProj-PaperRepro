"""诊断：为什么 LSKA（单独 +0.75）与 C2PSCA（单独 +1.88）串联后变成 -0.33。

两个模块在 backbone 末端**串联**（layer9 SPPF_LSKA -> layer10 C2PSCA），且都是乘性门控。
本脚本不训练，只做前向统计，检查组合模型里两级门控是否互相干扰：

1. SPPF_LSKA.lska 的输出就是直接乘到特征上的 attention 图（该实现没过 sigmoid，可正可负、
   无上界）：统计 mean / std / 负值比例 / |a|>1 比例，以及它对输入幅值的改变倍数。
2. CoAtt 的方向门控 a_h、a_w（sigmoid 后）：统计均值与"关死(<0.05)/全开(>0.95)"比例，
   看第二级坐标注意力是否被第一级的非归一化缩放推进饱和区。
3. 各模块输出的幅值（abs mean），看数值尺度是否逐级漂移。

用法：
    python train_code/analyze_fusion_stats.py --limit 24 --device 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch

from ultralytics import YOLO

RUNS = {
    "baseline": "runs/maize811/baseline_811_s42",
    "C2PSCA": "runs/maize811/C2PSCA_811_s42",
    "LSKA": "runs/maize811/LSKA_811_s42",
    "LSKA+C2PSCA": "runs/maize811/LSKAwithC2PSCA_811_s42",
}


def stat(t: torch.Tensor) -> dict:
    t = t.detach().float()
    a = t.abs()
    return {
        "mean": float(t.mean()),
        "std": float(t.std()),
        "absmean": float(a.mean()),
        "lt05": float((t < 0.05).float().mean()),
        "gt95": float((t > 0.95).float().mean()),
        "neg": float((t < 0).float().mean()),
        "gt1": float((a > 1).float().mean()),
    }


def fstat(t: torch.Tensor) -> dict:
    """特征图的空间细节度量：邻域相关（越小越"碎"）、零值占比、有效秩。"""
    t = t.detach().float()
    c = t.shape[1]
    flat = t[0].reshape(c, -1)
    sv = torch.linalg.svdvals(flat - flat.mean(1, keepdim=True))
    p = sv / sv.sum().clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p * (p + 1e-12).log()).sum()))
    # 相邻像素相关系数（沿 H 与 W 平均）
    a = t[:, :, 1:, :].reshape(-1)
    b = t[:, :, :-1, :].reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    corr_h = float((a * b).mean() / (a.std() * b.std() + 1e-12))
    return {
        "absmean": float(t.abs().mean()),
        "std": float(t.std()),
        "spatial_corr": corr_h,
        "eff_rank": eff_rank,
        "near_zero": float((t.abs() < 0.01).float().mean()),
    }


def sstat(t: torch.Tensor) -> dict:
    t = t.detach().float()
    return {"mean": float(t.mean()), "std": float(t.std()), "absmean": float(t.abs().mean())}


class Recorder:
    """挂在一个 nn.Sequential 上的前向钩子集合。"""

    def __init__(self, net: torch.nn.Sequential, with_gate: bool):
        self.net = net
        self.buf: dict[str, list] = {}
        self.handles = []
        for i, m in enumerate(net):
            cls = type(m).__name__
            if i in (9, 10, 16, 19, 22):
                self._h(m, f"F{i}", fstat)
            if cls in ("SPPF_LSKA", "PGSA_SPPF"):  # PGSA_SPPF 为新名，属性 lska 未变
                self._h(m, f"L{i}_out", lambda o: sstat(o))
                self._h(m.lska, f"L{i}_lska_in", lambda o: sstat(o), pre=True)
                self._h(m.lska, f"L{i}_lska_attn", stat)
            if cls == "C2PSCA" and with_gate:
                self._h(m, f"L{i}_out", lambda o: sstat(o))
                for bi, blk in enumerate(m.m):
                    self._h(blk.attn.conv_h, f"L{i}_b{bi}_gate_h", lambda o: stat(torch.sigmoid(o)))
                    self._h(blk.attn.conv_w, f"L{i}_b{bi}_gate_w", lambda o: stat(torch.sigmoid(o)))

    def _h(self, mod, name, fn, pre=False):
        if pre:

            def hook(m, inp):
                self.buf.setdefault(name, []).append(fn(inp[0]))

            self.handles.append(mod.register_forward_pre_hook(hook))
        else:

            def hook(m, inp, out):
                self.buf.setdefault(name, []).append(fn(out))

            self.handles.append(mod.register_forward_hook(hook))

    def reset(self):
        self.buf = {}

    def agg(self):
        return {k: {kk: float(np.mean([v[kk] for v in vs])) for kk in vs[0]} for k, vs in self.buf.items()}

    def close(self):
        for h in self.handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="runs/analysis/fusion_stats.json")
    args = ap.parse_args()

    from PIL import Image

    from ultralytics.data.augment import LetterBox

    dev = "cuda:0" if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    imgs = sorted((PROJECT / "datasets" / "maize" / "test" / "images").glob("*"))[: args.limit]
    lb = LetterBox((args.imgsz, args.imgsz), auto=False)
    xs = []
    for p in imgs:
        im = np.array(Image.open(p).convert("RGB"))
        xs.append(torch.from_numpy(lb(image=im)[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0)
    x = torch.stack(xs).to(dev)

    report = {}
    for name, rel in RUNS.items():
        model = YOLO(str(PROJECT / rel / "weights" / "best.pt"))
        net = model.model.eval().to(dev)
        net_seq = net.model if hasattr(net, "model") else net
        rec = Recorder(net_seq, with_gate=True)
        with torch.no_grad():
            net(x[:4])
        rec.reset()
        with torch.no_grad():
            for i in range(0, x.shape[0], 4):
                net(x[i : i + 4])
        report[name] = rec.agg()
        rec.close()
        del model, net
        torch.cuda.empty_cache()

    out = PROJECT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    mods = sorted({k for n in report for k in report[n] if k.endswith("_out")})
    print(f"\n{'模块输出 abs(mean)':28s}" + "".join(f"{n:>14s}" for n in RUNS))
    for k in mods:
        row = "".join(
            f"{report[n][k]['absmean']:14.3f}" if k in report[n] else f"{'-':>14s}" for n in RUNS
        )
        print(f"{k:28s}{row}")

    print("\n--- 一级 LSKA（未归一化，可正可负）---")
    print(f"{'model':14s}{'layer':8s}{'mean':>9s}{'std':>9s}{'neg%':>8s}{'|a|>1%':>9s}{'gain':>9s}")
    for n in ("LSKA", "LSKA+C2PSCA"):
        for k in sorted(report[n]):
            if k.endswith("_lska_attn"):
                v = report[n][k]
                i = k.split("_")[0]
                gi = report[n].get(f"{i}_lska_in", {}).get("absmean", float("nan"))
                print(
                    f"{n:14s}{i:8s}{v['mean']:+9.3f}{v['std']:9.3f}{v['neg']*100:8.1f}"
                    f"{v['gt1']*100:9.1f}{v['absmean']/gi:9.2f}"
                )

    print("\n--- 二级 C2PSCA 坐标门控 a_h / a_w ---")
    print(f"{'model':14s}{'gate':16s}{'mean':>8s}{'std':>8s}{'<0.05%':>9s}{'>0.95%':>9s}")
    for n in ("C2PSCA", "LSKA+C2PSCA"):
        for k in sorted(report[n]):
            if "gate" in k:
                v = report[n][k]
                print(
                    f"{n:14s}{k.split('_', 1)[1]:16s}{v['mean']:8.4f}{v['std']:8.4f}"
                    f"{v['lt05']*100:9.1f}{v['gt95']*100:9.1f}"
                )

    print("\n--- 关键层空间细节（spatial_corr 越小=纹理越碎，eff_rank 越大=通道越散）---")
    print(f"{'layer':6s}{'model':14s}{'absmean':>9s}{'spatial_corr':>14s}{'eff_rank':>10s}{'near_zero%':>12s}")
    for L in (9, 10, 16, 19, 22):
        for n in RUNS:
            v = report[n].get(f"F{L}")
            if v:
                print(
                    f"L{L:<5d}{n:14s}{v['absmean']:9.3f}{v['spatial_corr']:14.4f}"
                    f"{v['eff_rank']:10.1f}{v['near_zero']*100:12.1f}"
                )
        print()
    print(f"\njson -> {out}")


if __name__ == "__main__":
    main()
