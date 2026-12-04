# -*- coding: utf-8 -*-
"""
RTMDet-Ins-Tiny 参数量：raw + BN 折叠（对齐 ultralytics fused 口径）
====================================================================
RTMDet 无 one2one/one2many 双分支，其 fused 口径 = Conv/BN 折叠，与 YOLOv8n/YOLO11n 同理。

计算方式（不破坏模型）：
  fused = raw + Σ(新增 bias) − Σ(BN 的 weight+bias)
  对每个 Conv-BN 对：BN 参数 2C，折叠后若 conv 原本无 bias 则新增 C，净减 C。
另抽一层真实执行 fuse_conv_bn_eval，比对数值以验证公式。

用法（rtmdet 环境）：
    cd ~/MaizeProj/mmdetection
    /data3/zhengyuhan/conda/envs/rtmdet/bin/python ../rtmdet_deploy/rtmdet_params_fused.py \
        --config configs/rtmdet/rtmdet-ins-tiny_maize_400e.py \
        --checkpoint runs/rtmdet-ins-tiny_maize_400e/epoch_400.pth \
        --out ../rtmdet_deploy/repro/compare_params_rtmdet.json
"""

import argparse
import json
from pathlib import Path

import torch.nn as nn

BN_TYPES = (nn.modules.batchnorm._BatchNorm,)


def count(m):
    return sum(p.numel() for p in m.parameters())


def find_pairs(model):
    """返回 [(模块名, Conv2d, BN)]，覆盖 ConvModule 的 conv/norm 属性与裸 Sequential。"""
    pairs, seen = [], set()

    for name, m in model.named_modules():
        conv = getattr(m, "conv", None)
        bn = getattr(m, "norm", None)
        if bn is None:
            bn = getattr(m, "bn", None)
        if isinstance(conv, nn.Conv2d) and isinstance(bn, BN_TYPES):
            pairs.append((name, conv, bn))
            seen.add(id(conv))
            seen.add(id(bn))

    for name, m in model.named_modules():
        if not isinstance(m, nn.Sequential):
            continue
        mods = list(m)
        for i in range(len(mods) - 1):
            a, b = mods[i], mods[i + 1]
            if isinstance(a, nn.Conv2d) and isinstance(b, BN_TYPES) \
                    and id(a) not in seen and id(b) not in seen:
                pairs.append((f"{name}.{i}", a, b))
                seen.add(id(a))
                seen.add(id(b))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="../rtmdet_deploy/repro/compare_params_rtmdet.json")
    args = ap.parse_args()

    from mmdet.apis import init_detector

    model = init_detector(args.config, args.checkpoint, device="cpu").float().eval()
    raw = count(model)

    pairs = find_pairs(model)
    detail, delta = [], 0
    for name, conv, bn in pairs:
        n_bn = count(bn)
        n_add = 0 if conv.bias is not None else conv.out_channels
        delta += n_add - n_bn
        detail.append({"module": name, "out_ch": conv.out_channels,
                       "bn_params": n_bn, "new_bias": n_add, "net": n_add - n_bn})
    fused = raw + delta

    # 抽样验证公式：真实融合一层，比对参数量
    verify = "n/a"
    for name, conv, bn in pairs:
        if conv.bias is not None:
            continue
        try:
            from torch.nn.utils.fusion import fuse_conv_bn_eval
            before = count(conv) + count(bn)
            merged = fuse_conv_bn_eval(conv, bn)
            after = count(merged)
            verify = (f"{name}: conv+bn {before} -> {after} "
                      f"(Δ={after - before}, 公式预测 {conv.out_channels - count(bn)})")
        except Exception as e:  # noqa: BLE001
            verify = f"{name}: fuse failed {type(e).__name__}: {e}"
        break

    print(f"Conv-BN pairs        : {len(pairs)}")
    print(f"raw  params          : {raw}  ({raw/1e6:.4f} M)")
    print(f"BN-fold delta        : {delta:+d}")
    print(f"fused params (公式)  : {fused}  ({fused/1e6:.4f} M)")
    print(f"抽样验证             : {verify}")
    print("\n前 8 个 Conv-BN 对：")
    for d in detail[:8]:
        print("  %-44s out=%4d bn=%5d bias=%4d net=%+d"
              % (d["module"][-44:], d["out_ch"], d["bn_params"], d["new_bias"], d["net"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "name": "RTMDet-Ins-Tiny",
        "config": args.config, "checkpoint": args.checkpoint,
        "raw": raw, "fused": fused, "drop": -delta,
        "n_pairs": len(pairs), "verify": verify, "detail": detail,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    print("RTM_DONE")


if __name__ == "__main__":
    main()
