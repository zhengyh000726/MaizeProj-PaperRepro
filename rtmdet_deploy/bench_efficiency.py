# -*- coding: utf-8 -*-
"""
效率基准：Params / GFLOPs / FPS / 延迟 / 峰值显存 / CPU 前向
============================================================
同一套口径，避免"各框架自己报数"不可比：
  - GFLOPs：thop 统计 MACs × 2（ultralytics 与多数论文的记法），输入 1×3×640×640，fp32，eval，inference_mode
  - Params：原始结构 + Conv-BN 融合后（RTMDet 无官方 fuse，只有原始口径）
  - FPS(GPU)：batch=1，warmup 30 / 计时 200。
      · 吞吐口径：N 次连续调用，末尾同步一次，总时间 / N（kernel 可流水，等价流式 FPS）
      · 延迟口径：逐次 CUDA Event（含每次同步，偏高，作参考）
      · 纯前向 = 只跑 net(x)；端到端 = 原生 API（YOLO predict / mmdet inference_detector，
        输入同一张 BGR ndarray，不含磁盘 IO，含预处理 + NMS）
  - 峰值显存：纯前向吞吐循环内 max_memory_allocated
  - CPU 前向：单线程 fp32（边缘部署参考）

用法：
  # yolo26 环境
  python rtmdet_deploy/bench_efficiency.py --suite yolo   --out rtmdet_deploy/repro/bench_yolo.json --gpu 0
  # rtmdet 环境
  python rtmdet_deploy/bench_efficiency.py --suite rtmdet --out rtmdet_deploy/repro/bench_rtmdet.json \
      --config mmdetection/configs/rtmdet/rtmdet-ins-tiny_maize_400e.py \
      --checkpoint mmdetection/runs/rtmdet-ins-tiny_maize_400e/epoch_400.pth --gpu 0
  # 两个环境各跑一次，校准 torch 版本差异
  python rtmdet_deploy/bench_efficiency.py --suite micro --out rtmdet_deploy/repro/bench_micro_yolo.json
"""
import argparse
import copy
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn

IMGSZ = 640
WARMUP = 30
ITERS = 200
E2E_ITERS = 100
CPU_ITERS = 20
TEST_IMG = "datasets/maize/test/images/0151_jpg.rf.5f78e16d45c09c8c08d650bb82578426.jpg"

YOLO_MODELS = [
    ("YOLOv8n-seg", "runs/contrast811/yolov8n-seg_811_s42/weights/best.pt"),
    ("YOLO11n-seg", "runs/contrast811/yolo11n-seg_811_s42/weights/best.pt"),
    ("YOLO26n-seg", "runs/maize811/baseline_811_s42/weights/best.pt"),
    ("Ours", "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt"),
]


def install_legacy_shim():
    """旧权重里的 ultralytics.nn.custom.lska / .c2psca 引用需要补回来（Ours 依赖）。"""
    import sys
    import types

    import ultralytics.nn as unn
    from ultralytics.nn.modules.block import C2PSCA, CoAtt, PSCABlock
    from ultralytics.nn.spp.LSKA import LSKA, SPPF_LSKA

    pkg = types.ModuleType("ultralytics.nn.custom")
    pkg.__path__ = []
    lska = types.ModuleType("ultralytics.nn.custom.lska")
    lska.LSKA, lska.SPPF_LSKA = LSKA, SPPF_LSKA
    c2p = types.ModuleType("ultralytics.nn.custom.c2psca")
    c2p.C2PSCA, c2p.CoAtt, c2p.PSCABlock = C2PSCA, CoAtt, PSCABlock
    pkg.lska, pkg.c2psca = lska, c2p
    sys.modules.update({"ultralytics.nn.custom": pkg,
                        "ultralytics.nn.custom.lska": lska,
                        "ultralytics.nn.custom.c2psca": c2p})
    unn.custom = pkg


def manual_macs(net, imgsz=IMGSZ):
    """逐 Conv2d 统计 MACs（按 groups 正确折算 depthwise）。
    thop 在含 depthwise 的头部（如 RTMDet-Ins mask 分支）会严重高估，故以此为准；
    在 YOLOv8n-seg 上与 thop/官方 12.04 GFLOPs 一致，作为交叉校验保留。"""
    import torch.nn as nn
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

    m = copy.deepcopy(net).float().eval().cpu()
    hooks = [mod.register_forward_hook(mk(mod)) for mod in m.modules()
             if isinstance(mod, nn.Conv2d)]
    with torch.inference_mode():
        m(torch.zeros(1, 3, imgsz, imgsz))
    for h in hooks:
        h.remove()
    del m
    return sum(acc) / 1e9


def thop_flops(net, imgsz=IMGSZ):
    """返回 (MACs_G, FLOPs_G=2*MACs)。thop 在模块级别挂钩，不依赖输出类型。"""
    import thop
    m = copy.deepcopy(net).float().eval().cpu()
    x = torch.zeros(1, 3, imgsz, imgsz)
    with torch.inference_mode():
        macs, _ = thop.profile(m, inputs=(x,), verbose=False)
    del m
    return macs / 1e9, macs * 2 / 1e9


def count_params(net):
    raw = sum(p.numel() for p in net.parameters())
    fused = None
    try:
        net_f = copy.deepcopy(net)
        net_f.fuse()
        fused = sum(p.numel() for p in net_f.parameters())
        del net_f
    except Exception:
        pass
    return raw, fused


def burn_in(gpu, seconds=1.2):
    """先把 GPU 时钟拉起来（这张卡有功耗墙，冷/热状态差 10%+）。"""
    a = torch.randn(4096, 4096, device=f"cuda:{gpu}")
    t_end = time.time() + seconds
    with torch.inference_mode():
        while time.time() < t_end:
            a = a @ a / a.norm()
    del a
    torch.cuda.synchronize()


def bench_gpu(fn, warmup=WARMUP, iters=ITERS, repeat=3):
    """返回 (吞吐 ms/次, 逐次延迟均值 ms, 延迟标准差)；吞吐取 3 轮中位数。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    tputs = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        tputs.append((time.perf_counter() - t0) * 1000 / iters)
    tput = statistics.median(tputs)

    lat = []
    for _ in range(min(iters, 60)):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        lat.append(s.elapsed_time(e))
    return tput, statistics.mean(lat), statistics.pstdev(lat)


def bench_bs8(net, gpu, bs=8, iters=50):
    """bs=8 吞吐：反映 GPU 打满时的每图耗时，bs=1 时主要受 kernel 启动开销限制。"""
    x = torch.zeros(bs, 3, IMGSZ, IMGSZ, device=f"cuda:{gpu}")

    def f():
        with torch.inference_mode():
            net(x)

    for _ in range(15):
        f()
    torch.cuda.synchronize()
    rounds = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(iters):
            f()
        torch.cuda.synchronize()
        rounds.append((time.perf_counter() - t0) * 1000 / iters)
    ms_total = statistics.median(rounds)
    return ms_total, ms_total / bs, bs * 1000 / ms_total


def bench_wall(fn, warmup=10, iters=E2E_ITERS, repeat=3):
    for _ in range(warmup):
        fn()
    rounds = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        rounds.append((time.perf_counter() - t0) * 1000 / iters)
    m = statistics.median(rounds)
    return m, m, statistics.pstdev(rounds)


def bench_yolo(gpu):
    install_legacy_shim()
    import cv2
    from ultralytics import YOLO

    dev = torch.device(f"cuda:{gpu}")
    img = cv2.imread(TEST_IMG)
    assert img is not None, TEST_IMG
    rows = []
    for name, w in YOLO_MODELS:
        if not Path(w).exists():
            print(f"[skip] {name}: {w} 不存在")
            continue
        print(f"\n===== {name} =====", flush=True)
        m = YOLO(w)
        net = m.model.float().eval()
        raw, fused = count_params(net)
        macs_g = manual_macs(net)
        macs_thop, _ = thop_flops(net)
        flops_g = macs_g * 2
        print(f"  params {raw/1e6:.3f}M (fuse {fused/1e6 if fused else -1:.3f}M)  "
              f"MACs {macs_g:.2f}G (thop {macs_thop:.2f}G)  GFLOPs {flops_g:.2f}", flush=True)

        net = net.to(dev)
        x = torch.zeros(1, 3, IMGSZ, IMGSZ, device=dev)

        def _fwd():
            with torch.inference_mode():
                net(x)

        burn_in(gpu)
        _fwd()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)
        ms_fwd, lat_fwd, sd_fwd = bench_gpu(_fwd)
        mem = torch.cuda.max_memory_allocated(dev) / 2 ** 20
        print(f"  纯前向 {ms_fwd:.2f} ms -> {1000/ms_fwd:.1f} FPS (延迟 {lat_fwd:.2f} ms), "
              f"峰值显存 {mem:.0f} MB", flush=True)

        ms_e2e, lat_e2e, sd_e2e = bench_wall(
            lambda: m.predict(source=img, imgsz=IMGSZ, conf=0.25, iou=0.7,
                              verbose=False, device=gpu, save=False))
        print(f"  端到端 {ms_e2e:.2f} ms -> {1000/ms_e2e:.1f} FPS", flush=True)

        ms_b8_total, ms_b8_img, fps_b8 = bench_bs8(net, gpu)
        print(f"  bs=8吞吐 {ms_b8_total:.2f} ms/batch -> {fps_b8:.0f} img/s ({ms_b8_img:.2f} ms/img)", flush=True)

        net_cpu = copy.deepcopy(net).float().cpu().eval()
        torch.set_num_threads(1)
        xc = torch.zeros(1, 3, IMGSZ, IMGSZ)
        with torch.inference_mode():
            for _ in range(3):
                net_cpu(xc)
            ts = []
            for _ in range(CPU_ITERS):
                t0 = time.perf_counter()
                net_cpu(xc)
                ts.append((time.perf_counter() - t0) * 1000)
        ms_cpu = statistics.mean(ts)
        print(f"  CPU单线程前向 {ms_cpu:.1f} ms -> {1000/ms_cpu:.2f} FPS", flush=True)
        del net_cpu

        rows.append(dict(model=name, weights=w, params_M=raw / 1e6,
                         params_fused_M=(fused / 1e6) if fused else None,
                         macs_G=macs_g, macs_thop_G=macs_thop, flops_G=flops_g,
                         fps_forward=1000 / ms_fwd, ms_forward=ms_fwd,
                         lat_forward=lat_fwd, lat_forward_std=sd_fwd,
                         fps_e2e=1000 / ms_e2e, ms_e2e=ms_e2e, lat_e2e=lat_e2e,
                         mem_MB=mem, cpu_ms=ms_cpu, cpu_fps=1000 / ms_cpu,
                         ms_bs8_per_img=ms_b8_img, fps_bs8=fps_b8,
                         size_MB=os.path.getsize(w) / 2 ** 20,
                         imgsz=IMGSZ, batch=1, gpu=f"A100-PCIE-40GB #{gpu}",
                         env=f"yolo26/torch{torch.__version__}"))
        del net
        torch.cuda.empty_cache()
    return rows


def bench_rtmdet(gpu, config, checkpoint, name="RTMDet-Ins-Tiny"):
    import cv2
    from mmdet.apis import init_detector, inference_detector

    dev = torch.device(f"cuda:{gpu}")
    model = init_detector(config, checkpoint, device=str(dev))
    net = model
    raw = sum(p.numel() for p in net.parameters())
    macs_g = manual_macs(net, IMGSZ)
    macs_thop, _ = thop_flops(net, IMGSZ)
    flops_g = macs_g * 2
    print(f"\n===== {name} =====")
    print(f"  params {raw/1e6:.3f}M  MACs {macs_g:.2f}G (thop {macs_thop:.2f}G)  GFLOPs {flops_g:.2f}", flush=True)

    x = torch.zeros(1, 3, IMGSZ, IMGSZ, device=dev)

    def _fwd():
        with torch.inference_mode():
            net(x)

    burn_in(gpu)
    _fwd()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    ms_fwd, lat_fwd, sd_fwd = bench_gpu(_fwd)
    mem = torch.cuda.max_memory_allocated(dev) / 2 ** 20
    print(f"  纯前向 {ms_fwd:.2f} ms -> {1000/ms_fwd:.1f} FPS (延迟 {lat_fwd:.2f} ms), "
          f"峰值显存 {mem:.0f} MB", flush=True)

    img = cv2.imread(TEST_IMG)
    assert img is not None
    ms_e2e, lat_e2e, sd_e2e = bench_wall(lambda: inference_detector(model, img), warmup=5)
    print(f"  端到端 {ms_e2e:.2f} ms -> {1000/ms_e2e:.1f} FPS", flush=True)

    ms_b8_total, ms_b8_img, fps_b8 = bench_bs8(net, gpu)
    print(f"  bs=8吞吐 {ms_b8_total:.2f} ms/batch -> {fps_b8:.0f} img/s ({ms_b8_img:.2f} ms/img)", flush=True)

    net_cpu = copy.deepcopy(net).float().cpu().eval()
    torch.set_num_threads(1)
    xc = torch.zeros(1, 3, IMGSZ, IMGSZ)
    with torch.inference_mode():
        for _ in range(3):
            net_cpu(xc)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            net_cpu(xc)
            ts.append((time.perf_counter() - t0) * 1000)
    ms_cpu = statistics.mean(ts)
    print(f"  CPU单线程前向 {ms_cpu:.1f} ms -> {1000/ms_cpu:.2f} FPS", flush=True)

    return [dict(model=name, weights=checkpoint, params_M=raw / 1e6, params_fused_M=None,
                 macs_G=macs_g, macs_thop_G=macs_thop, flops_G=flops_g,
                 fps_forward=1000 / ms_fwd, ms_forward=ms_fwd,
                 lat_forward=lat_fwd, lat_forward_std=sd_fwd,
                 fps_e2e=1000 / ms_e2e, ms_e2e=ms_e2e, lat_e2e=lat_e2e,
                 mem_MB=mem, cpu_ms=ms_cpu, cpu_fps=1000 / ms_cpu,
                 ms_bs8_per_img=ms_b8_img, fps_bs8=fps_b8,
                 size_MB=os.path.getsize(checkpoint) / 2 ** 20,
                 imgsz=IMGSZ, batch=1, gpu=f"A100-PCIE-40GB #{gpu}",
                 env=f"rtmdet/torch{torch.__version__}")]


def bench_micro(gpu):
    """环境偏差校准：两个环境跑同一个纯 conv 网络，比较 ms 差异（也与理论 FLOPs 对照）。"""
    net = nn.Sequential(
        nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64),
    ).to(f"cuda:{gpu}").eval()
    x = torch.randn(16, 64, 160, 160, device=f"cuda:{gpu}")

    def _f():
        with torch.inference_mode():
            net(x)

    ms, lat, sd = bench_gpu(_f, warmup=20, iters=100)
    tflops = (16 * 64 * 64 * 9 * 160 * 160 * 3 * 2) / 1e9 / (ms / 1000) / 1000
    print(f"MICRO ms={ms:.3f} tflops={tflops:.2f}")
    return [dict(model="micro_conv", ms_forward=ms, lat_forward=lat, tflops=tflops,
                 env=f"torch{torch.__version__}")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["yolo", "rtmdet", "micro"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--config")
    ap.add_argument("--checkpoint")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if args.suite == "yolo":
        rows = bench_yolo(args.gpu)
    elif args.suite == "rtmdet":
        rows = bench_rtmdet(args.gpu, args.config, args.checkpoint)
    else:
        rows = bench_micro(args.gpu)

    Path(args.out).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("BENCH_DONE", args.out)


if __name__ == "__main__":
    main()
