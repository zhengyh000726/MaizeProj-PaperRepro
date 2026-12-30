#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比实验训练：YOLOv8n-seg / YOLO11n-seg（玉米幼株与杂草实例分割，固定 8:1:1 划分）。

用法（服务器）：
    python train_contrast.py --device 0                       # 默认跑 v8n-seg + 11n-seg
    python train_contrast.py --models yolov8n-seg --device 0  # 只跑其中一个
    python train_contrast.py --dry-run --device cpu           # 只构建模型核对参数量

与 train_811.py 的关系：训练口径完全一致（epochs=400 / patience=0 / batch=64 /
seed=42 / cos_lr / warmup_bias_lr=0 / close_mosaic=10 / cache=ram / deterministic），
只是把模型从 yolo26-seg 换成官方 v8 / 11 的 n 尺度 seg 结构 + 对应 COCO 预训练权重，
用于论文的对比实验（comparison models）表。

说明：
- run 目录：runs/contrast811/{tag}_811_s{seed}（与 runs/maize811 分开，避免混入 eval_811.py 的全量扫描）
- 训练结束后自动在 valid 上评估并保存 {run}_result.json（字段与 train_811.py 一致）
- test 集评估：python train_code/eval_811.py --weights runs/contrast811/* --splits test
- scale 说明：yolov8-seg.yaml / yolo11-seg.yaml 的 scales 字典首项都是 n，
  未在文件名中指定 scale 时 parse_model 默认取 'n'（会打一条 warning，属预期行为）；
  训练前会打印参数量供核对（v8n-seg ≈ 3.4M，11n-seg ≈ 2.9M）
- optimizer 沿用 auto：400 轮 × 12 iters = 4800 < 10000 → AdamW，与 runs/maize811 的 400 轮口径相同
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from pathlib import Path

# 项目根 = train_code 的上一级；保证用本项目内裁剪版的 ultralytics
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ultralytics  # noqa: E402  (必须在 sys.path 注入之后 import)

from ultralytics import YOLO  # noqa: E402


# 对比模型注册表：tag -> (结构 yaml, COCO 预训练权重)
MODELS: dict[str, tuple[str, str]] = {
    "yolov8n-seg": ("ultralytics/cfg/models/v8/yolov8-seg.yaml", "weights/yolov8n-seg.pt"),
    "yolo11n-seg": ("ultralytics/cfg/models/11/yolo11-seg.yaml", "weights/yolo11n-seg.pt"),
    # 新增：官方 Ultralytics 8.4.26 的 YOLO12-seg 结构 + 上游 seg release 的 n 级权重
    "yolo12n-seg": ("ultralytics/cfg/models/12/yolo12-seg.yaml", "weights/yolov12n-seg.pt"),
}


def rel2abs(p: str | Path) -> str:
    """相对路径按项目根解析，绝对路径原样返回。"""
    q = Path(p)
    return str(q if q.is_absolute() else (ROOT / q).resolve())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8n-seg / YOLO11n-seg 对比实验训练（固定 8:1:1）")
    p.add_argument("--models", default="yolov8n-seg,yolo11n-seg",
                   help=f"逗号分隔的模型 tag，可选：{', '.join(MODELS)}")
    p.add_argument("--data", default="ultralytics/cfg/datasets/maize_811.yaml",
                   help="数据集 yaml（固定 8:1:1：train/valid/test 互斥）")
    p.add_argument("--seed", type=int, default=42, help="随机种子，与 811 主实验一致固定 42")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="3", help="如 0 / 0,1 / cpu")
    p.add_argument("--patience", type=int, default=0, help="早停轮数（主实验口径为 0，即跑满）")
    p.add_argument("--optimizer", default="auto",
                   help="默认 auto（4800 iters -> AdamW，与 811 主实验一致）")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--project", default="runs/contrast811")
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
            raise SystemExit(f"run 目录已存在：{path}\n加 --overwrite 覆盖重跑")
        shutil.rmtree(path)


def train_one(tag: str, model_yaml: str, pretrained: str, args: argparse.Namespace,
              name: str) -> tuple[Path, float]:
    """训练单个对比模型，返回 (best.pt 路径, 参数量 M)。"""
    run_dir = args.project_abs / name
    prepare_run_dir(run_dir, args.overwrite)

    model = YOLO(model_yaml)
    n_params = sum(p.numel() for p in model.model.parameters()) / 1e6
    print(f"\n[{tag}] 结构 yaml: {model_yaml}")
    print(f"[{tag}] 预训练权重: {pretrained}  -> {'存在' if Path(pretrained).exists() else '不存在!'}")
    print(f"[{tag}] 参数量: {n_params:.3f} M")

    if args.dry_run:
        return Path(), n_params

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        pretrained=pretrained,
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
        raise RuntimeError(f"训练结束但没有 best.pt：{best}")
    return best, n_params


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
    args.data = rel2abs(args.data)
    args.project_abs = Path(rel2abs(args.project))
    args.project_abs.mkdir(parents=True, exist_ok=True)

    tags = [t.strip() for t in args.models.split(",") if t.strip()]
    unknown = [t for t in tags if t not in MODELS]
    if unknown:
        raise SystemExit(f"未知模型 tag：{unknown}，可选：{', '.join(MODELS)}")

    print(f"ultralytics : {ultralytics.__file__}  (v{ultralytics.__version__})")
    print(f"项目根      : {ROOT}")
    print(f"数据        : {args.data}")
    print(f"对比模型    : {tags}")
    print(f"epochs      : {args.epochs}, patience={args.patience}, "
          f"imgsz={args.imgsz}, batch={args.batch}, optimizer={args.optimizer}")
    print(f"输出目录    : {args.project_abs}")

    failed: dict[str, str] = {}
    for idx, tag in enumerate(tags, 1):
        model_yaml, pretrained = MODELS[tag]
        model_yaml, pretrained = rel2abs(model_yaml), rel2abs(pretrained)
        run_name = f"{tag}_811_s{args.seed}"
        print(f"\n{'#' * 64}")
        print(f"# [{idx}/{len(tags)}] {tag}  ->  run: {run_name}")
        print(f"{'#' * 64}")

        try:
            best, n_params = train_one(tag, model_yaml, pretrained, args, run_name)
        except SystemExit:
            raise
        except Exception as e:  # 一个模型失败不影响后续模型
            failed[tag] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            continue
        if args.dry_run:
            continue

        print(f"\n[{tag}] 训练完成，best 权重：{best}")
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
            "params_M": round(n_params, 3),
            "model": metrics,
        }
        out_json = args.project_abs / f"{run_name}_result.json"
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{tag}] 结果已保存：{out_json}")

    print("\n" + "=" * 64)
    if failed:
        print(f"失败的模型：{failed}")
    print("test 集评估（训练完成后）：")
    print(f"  python train_code/eval_811.py --weights {args.project_abs}* --splits test --device <gpu>")
    print("=" * 64)


if __name__ == "__main__":
    main()
