#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLO26n-seg 基线训练（玉米幼株与杂草实例分割，固定 8:1:1 划分）。

用法（服务器）：
    python train_811.py --device 0

说明：
- 模型：ultralytics/cfg/models/26/yolo26-seg.yaml（官方默认结构，n 尺度由权重决定）
- 预训练权重：weights/yolo26n-seg.pt（COCO 预训练，加载 backbone 权重做迁移）
- 数据：ultralytics/cfg/datasets/maize_811.yaml（train 706 / valid 88 / test 89，三者互斥）
- epochs=400、patience=0、seed=42 固定为论文复现口径
- 训练结束后自动在 valid 上评估，并保存指标 JSON（{run}_result.json）
- test 集不参与本脚本；训练完成后用 train_code/eval_811.py 单独评估 best.pt

与 train_baseline_5fold.py 的区别：去掉了全部 fold 相关逻辑（--fold、折号数据 yaml、
fold 命名），改用固定的 8:1:1 划分。注意 cos_lr 的日程跟随 epochs，本脚本产出的
结果与 1000-epoch 口径的历史 run 不可直接混在一张表里对比。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# 项目根 = train_code 的上一级；无论从哪里启动，都保证用本项目内裁剪版的 ultralytics，
# 而不是被服务器上 editable 安装的旧仓库（~/YOLO26）抢走 import。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ultralytics  # noqa: E402  (必须在 sys.path 注入之后 import)

from ultralytics import YOLO  # noqa: E402


def rel2abs(p: str | Path) -> str:
    """相对路径按项目根解析，绝对路径原样返回。"""
    q = Path(p)
    return str(q if q.is_absolute() else (ROOT / q).resolve())


def derive_tag(model_yaml: str) -> str:
    """从模型 yaml 名推导实验标签：yolo26-seg -> baseline；yolo26-seg-PGSA -> PGSA。"""
    stem = Path(model_yaml).stem
    if stem in {"yolo26-seg", "yolo26"}:
        return "baseline"
    for prefix in ("yolo26-seg-", "yolo26-", "yolo26n-seg", "yolo26-seg"):
        if stem.startswith(prefix) and len(stem) > len(prefix):
            return stem[len(prefix):].lstrip("-_")
    return stem


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLO26n-seg 玉米-杂草实例分割训练（固定 8:1:1）")
    p.add_argument("--model", default="ultralytics/cfg/models/26/yolo26-seg-PGSAwithC2PSCA.yaml",
                   help="模型结构 yaml（默认论文 Ours；基线/消融请显式指定）")
    p.add_argument("--data", default="ultralytics/cfg/datasets/maize_811.yaml",
                   help="数据集 yaml（固定 8:1:1：train/valid/test 互斥）")
    p.add_argument("--seed", type=int, default=42, help="随机种子，本口径固定 42")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="1", help="如 0 / 0,1 / cpu")
    p.add_argument("--patience", type=int, default=0, help="早停轮数")
    p.add_argument("--optimizer", default="auto",
                   help="ultralytics 优化器选择，默认 auto（基线不改超参）")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--pretrained", default="weights/yolo26n-seg.pt",
                   help="COCO 预训练权重，用于迁移学习")
    p.add_argument("--project", default="runs/maize811")
    p.add_argument("--cache", default="ram", help="ram / disk / false")
    p.add_argument("--amp", dest="amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--deterministic", dest="deterministic", action="store_true", default=True)
    p.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    p.add_argument("--overwrite", action="store_true", help="删除同名 run 目录后重跑")
    p.add_argument("--dry-run", action="store_true", help="只构建模型并打印配置，不训练")
    return p.parse_args()


def cache_value(v: str):
    v = str(v).lower()
    if v in {"none", "false", "0", ""}:
        return False
    return v


def prepare_run_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise SystemExit(f"run 目录已存在：{path}\n换一个 --model/--seed，或加 --overwrite")
        shutil.rmtree(path)


def train_one(model_yaml: str, args: argparse.Namespace, name: str) -> Path:
    run_dir = args.project_abs / name
    prepare_run_dir(run_dir, args.overwrite)
    model = YOLO(model_yaml)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        pretrained=args.pretrained,
        cache=cache_value(args.cache),
        seed=args.seed,
        deterministic=args.deterministic,
        amp=args.amp,
        optimizer=args.optimizer,
        momentum=args.momentum,
        patience=args.patience,
        cos_lr=True,
        warmup_bias_lr=0.0,
        close_mosaic=args.close_mosaic,
        plots=True,
        project=str(args.project_abs),
        name=name,
        exist_ok=False,
    )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"训练结束但没有 best.pt：{best}")
    return best


def evaluate(weights: Path, args: argparse.Namespace, name: str) -> dict:
    model = YOLO(str(weights))
    metrics = model.val(
        data=args.data,
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        plots=True,
        project=str(args.project_abs),
        name=name,
        exist_ok=True,
    )
    out = {
        "weights": str(weights),
        "mask_mAP50": float(metrics.results_dict.get("metrics/mAP50(M)", float("nan"))),
        "mask_mAP50_95": float(metrics.results_dict.get("metrics/mAP50-95(M)", float("nan"))),
        "box_mAP50": float(metrics.results_dict.get("metrics/mAP50(B)", float("nan"))),
        "box_mAP50_95": float(metrics.results_dict.get("metrics/mAP50-95(B)", float("nan"))),
        "per_class": {},
    }
    seg = metrics.seg
    for i, c in enumerate(seg.ap_class_index):
        class_name = metrics.names[int(c)]
        out["per_class"][class_name] = {
            "AP50": float(seg.ap50[i]),
            "AP50_95": float(seg.ap[i]),
        }
    return out


def print_metrics(m: dict, name: str) -> None:
    print("\n" + "=" * 64)
    print(f"评估结果（valid）：{name}")
    print("=" * 64)
    print(f"  Mask mAP50    : {m['mask_mAP50']:.4f}")
    print(f"  Mask mAP50-95 : {m['mask_mAP50_95']:.4f}")
    print(f"  Box  mAP50    : {m['box_mAP50']:.4f}")
    print(f"  Box  mAP50-95 : {m['box_mAP50_95']:.4f}")
    if m["per_class"]:
        print("  per-class mask AP:")
        for cls, v in m["per_class"].items():
            print(f"    {cls:<8} AP50={v['AP50']:.4f}  AP50-95={v['AP50_95']:.4f}")
    print("=" * 64)


def main() -> None:
    args = parse_args()
    # 所有路径统一按项目根解析，脚本从任何 cwd 启动都一致
    args.model = rel2abs(args.model)
    args.data = rel2abs(args.data)
    args.pretrained = rel2abs(args.pretrained)
    args.project_abs = Path(rel2abs(args.project))
    args.project_abs.mkdir(parents=True, exist_ok=True)

    print(f"ultralytics : {ultralytics.__file__}  (v{ultralytics.__version__})")
    print(f"项目根      : {ROOT}")
    print(f"预训练权重  : {args.pretrained}  -> {'存在' if Path(args.pretrained).exists() else '不存在!'}")

    tag = derive_tag(args.model)
    run_name = f"{tag}_811_s{args.seed}"
    print(f"模型        : {args.model}")
    print(f"数据        : {args.data}")
    print(f"tag/seed    : {tag} / {args.seed}")
    print(f"epochs      : {args.epochs}, patience={args.patience}, "
          f"imgsz={args.imgsz}, batch={args.batch}, optimizer={args.optimizer}")

    # 构建检查：不训练也能发现 yaml/通道错误
    model_obj = YOLO(args.model).model
    n_params = sum(p.numel() for p in model_obj.parameters()) / 1e6
    print(f"模型参数量  : {n_params:.3f} M")

    if args.dry_run:
        print("[dry-run] 只构建模型，不训练。")
        return

    best = train_one(args.model, args, run_name)
    print(f"\n训练完成，best 权重：{best}")

    metrics = evaluate(best, args, f"val_{run_name}")
    print_metrics(metrics, run_name)

    result = {
        "split": "8:1:1",
        "seed": args.seed,
        "data": args.data,
        "epochs": args.epochs,
        "patience": args.patience,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "optimizer": args.optimizer,
        "params_M": n_params,
        "model": metrics,
    }
    out_json = args.project_abs / f"{run_name}_result.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已保存：{out_json}")
    print("test 集评估：python train_code/eval_on_test.py "
          f"--weights {args.project_abs / run_name}")


if __name__ == "__main__":
    main()
