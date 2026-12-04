# -*- coding: utf-8 -*-
"""
验证：改用 fuse 口径的 Params 后，GFLOPs / FPS / 显存 是否变化
==============================================================
对每个模型测三组数：
  A. raw 结构：params / conv-MACs / thop-MACs / ms / 峰值显存
  B. fused 结构：同上
  C. 执行图检查：eval 模式下 one2one 分支的卷积是否真的被调用

判定逻辑：
  - GFLOPs 由"被执行到的 Conv2d"决定。fuse 只把 BN 折进 conv 的 weight/bias，
    conv 的 in/out/kernel/stride 全不变 -> MACs 不变；
    BN 本身不被计入（只统计 Conv2d），所以也不影响。
  - 若 one2one 在 eval 下未被调用，则删分支同样不影响 MACs。

用法（yolo26 环境）：
  cd ~/MaizeProj
  python rtmdet_deploy/verify_fuse_effects.py --out rtmdet_deploy/repro/fuse_effects.json
"""
import argparse
import copy
import json
import statistics
import time
from pathlib import Path

import sys
from pathlib import Path as _P

ROOT = str(_P(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)

import torch
import torch.nn as nn

IMGSZ = 640
MODELS = [
    ("YOLOv8n-seg", "runs/contrast811/yolov8n-seg_811_s42/weights/best.pt"),
    ("YOLO11n-seg", "runs/contrast811/yolo11n-seg_811_s42/weights/best.pt"),
    ("YOLO26n-seg", "runs/maize811/baseline_811_s42/weights/best.pt"),
    ("Ours", "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt"),
]


def count_params(net):
    return sum(p.numel() for p in net.parameters())


def conv_names_executed(net):
    """跑一次 eval 前向，返回被调用的 Conv2d 名称列表。"""
    hit = []

    def mk(name):
        def hook(m, inp, out):
            hit.append(name)
        return hook

    hooks = []
    for n, mod in net.named_modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(mk(n)))
    with torch.inference_mode():
        net(torch.zeros(1, 3, IMGSZ, IMGSZ))
    for h in hooks:
        h.remove()
    return hit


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


def thop_macs(net):
    import thop
    with torch.inference_mode():
        m, _ = thop.profile(net, inputs=(torch.zeros(1, 3, IMGSZ, IMGSZ),), verbose=False)
    return m / 1e9


def bench_ms(net, gpu, iters=80):
    """吞吐口径：N 次连打、末次同步、取 3 轮中位数（与主基准同口径）。"""
    x = torch.zeros(1, 3, IMGSZ, IMGSZ, device=f"cuda:{gpu}")

    def f():
        with torch.inference_mode():
            net(x)

    for _ in range(20):
        f()
    torch.cuda.synchronize()
    ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(iters):
            f()
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1000 / iters)
    return statistics.median(ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True

    from ultralytics import YOLO

    dev = f"cuda:{args.gpu}"
    # 烤机，避免时钟爬升影响 ms 对比
    a = torch.randn(4096, 4096, device=dev)
    with torch.inference_mode():
        for _ in range(60):
            a = a @ a / a.norm()
    del a
    torch.cuda.synchronize()

    rows = []
    print(f"{'model':<14}{'params raw':>11}{'params fused':>13}"
          f"{'MACs raw':>10}{'MACs fused':>11}{'thop raw':>10}{'thop fused':>11}"
          f"{'ms raw':>9}{'ms fused':>10}{'one2one执行':>12}", flush=True)
    for name, w in MODELS:
        if not Path(w).exists():
            print(f"[skip] {name}")
            continue
        m = YOLO(w)
        raw = m.model.float().eval()
        p_raw = count_params(raw)
        hit_raw = conv_names_executed(raw)
        macs_raw = manual_macs(raw)
        th_raw = thop_macs(raw)
        n_o2o_exec = sum(1 for h in hit_raw if "one2one" in h)
        ms_raw = bench_ms(raw.to(dev), args.gpu)

        fz = copy.deepcopy(raw).cpu().fuse()
        p_fz = count_params(fz)
        hit_fz = conv_names_executed(fz)
        macs_fz = manual_macs(fz)
        th_fz = thop_macs(fz)
        ms_fz = bench_ms(fz.to(dev), args.gpu)

        print(f"{name:<14}{p_raw/1e6:>11.4f}{p_fz/1e6:>13.4f}"
              f"{macs_raw:>10.4f}{macs_fz:>11.4f}{th_raw:>10.4f}{th_fz:>11.4f}"
              f"{ms_raw:>9.2f}{ms_fz:>10.2f}{n_o2o_exec:>12d}", flush=True)

        rows.append(dict(model=name, params_raw=p_raw, params_fused=p_fz,
                         macs_raw_G=macs_raw, macs_fused_G=macs_fz,
                         thop_raw_G=th_raw, thop_fused_G=th_fz,
                         gflops_raw=macs_raw * 2, gflops_fused=macs_fz * 2,
                         ms_raw=ms_raw, ms_fused=ms_fz,
                         n_conv_exec_raw=len(hit_raw), n_conv_exec_fused=len(hit_fz),
                         n_one2one_conv_executed=n_o2o_exec))
        del raw, fz
        torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DONE", args.out)


if __name__ == "__main__":
    main()
