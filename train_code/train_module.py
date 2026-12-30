#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""通用新增模块训练脚本（YOLO26-seg / 玉米-杂草实例分割）。

一个脚本跑完所有训练流程：任意模型配置 yaml + 任意 fold/seed 组合 + 可选基线对照 +
指标汇总导出。模型结构由 `--model` 指定，脚本本身与具体模块无关。

常用示例
--------
1) 训练基线（单折单种子，结束自动评估）：
    python train_module.py --model ultralytics/cfg/models/26/yolo26-seg.yaml --fold 0

2) 训练新模块并与基线对照（每个 fold/seed 自动复用已有基线权重，没有才训练）：
    python train_module.py \
        --model ultralytics/cfg/models/26/yolo26-seg-P2P3Gate.yaml \
        --baseline-model ultralytics/cfg/models/26/yolo26-seg.yaml \
        --tag P2P3Gate --fold 0 --seed 0

3) 全 5 折 × 3 个种子（结果自动汇总 mean±std，并落盘 summary.json）：
    python train_module.py --model .../yolo26-seg-P2P3Gate.yaml \
        --baseline-model .../yolo26-seg.yaml --tag P2P3Gate \
        --folds 0,1,2,3,4 --seeds 0,1,2 --device 0

4) 只评估已有权重（不训练）：
    python train_module.py --eval-only --weights runs/maize/xxx/weights/best.pt --fold 0

5) 断点续训：
    python train_module.py --resume runs/maize/<run>/weights/last.pt

6) 只验证配置/通道是否正确（不训练）：
    python train_module.py --model .../yolo26-seg-P2P3Gate.yaml --dry-run

约定
----
- 路径：相对路径一律按项目根解析，脚本从任何 cwd 启动都一致。
- 预训练：`--pretrained` 默认 weights/yolo26n-seg.pt，仅当 --model 是 .yaml 时使用。
- 优化器：默认 optimizer=auto（不传 lr0），由 ultralytics 按总迭代数决定
  （>10000 步选 MuSGD，否则 AdamW）；手动指定 --optimizer 时建议同时给 --lr0。
- 超参：显式写死的只有 cos_lr=True 与 close_mosaic（与既往 pilot 实验保持一致），
  其余全部走 ultralytics 默认值，避免基线被无意改动。
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
from pathlib import Path

# 项目根 = train_code 的上一级；无论从哪里启动，都保证用本项目内裁剪版的 ultralytics，
# 而不是被服务器上 editable 安装的旧仓库（~/YOLO26）抢走 import。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ultralytics  # noqa: E402  (必须在 sys.path 注入之后 import)

from ultralytics import YOLO  # noqa: E402

METRIC_KEYS = [
    ("mask_mAP50_95", "Mask mAP50-95"),
    ("mask_mAP50", "Mask mAP50"),
    ("box_mAP50_95", "Box mAP50-95"),
    ("box_mAP50", "Box mAP50"),
]


# --------------------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="通用 YOLO26-seg 训练脚本：任意模型 yaml + 多折多种子 + 可选基线对照",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # 模型与数据
    p.add_argument("--model", default="ultralytics/cfg/models/26/yolo26-seg-PGSAwithC2PSCA.yaml",
                   help="模型配置 yaml（或 .pt 权重）路径")
    p.add_argument("--data", default=None,
                   help="数据集 yaml；默认按 fold 取 ultralytics/cfg/datasets/maize_fold{fold}.yaml")
    p.add_argument("--folds", default="4", help="折号列表，逗号分隔，如 0,1,2,3,4")
    p.add_argument("--seeds", default="0", help="随机种子列表，逗号分隔，如 0,1,2")

    # 训练超参
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="1", help="如 0 / 0,1 / cpu")
    p.add_argument("--patience", type=int, default=150, help="早停轮数")
    p.add_argument("--optimizer", default="auto",
                   help="auto / SGD / MuSGD / AdamW / Adam / Adamax / NAdam / RAdam / RMSprop")
    p.add_argument("--lr0", type=float, default=None,
                   help="初始学习率；不给则用 ultralytics 默认（optimizer=auto 时会自动决定）")
    p.add_argument("--momentum", type=float, default=None, help="不给则用 ultralytics 默认")
    p.add_argument("--close-mosaic", type=int, default=10, help="最后 N 轮关闭 mosaic")
    p.add_argument("--cos-lr", dest="cos_lr", action="store_true", default=True)
    p.add_argument("--no-cos-lr", dest="cos_lr", action="store_false")
    p.add_argument("--pretrained", default="weights/yolo26n-seg.pt",
                   help="预训练权重（仅 --model 为 yaml 时生效）；传 none 表示不加载")
    p.add_argument("--cache", default="ram", help="ram / disk / none")
    p.add_argument("--amp", dest="amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--deterministic", dest="deterministic", action="store_true", default=True)
    p.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    # 额外透传：任意 ultralytics 训练参数，如 --extra degrees=10 --extra shear=5
    p.add_argument("--extra", nargs="*", default=None,
                   help="额外的 ultralytics 训练参数，形如 key=value（可多个）")

    # 输出与对照
    p.add_argument("--project", default="runs/maize")
    p.add_argument("--tag", default=None,
                   help="实验标签（用于 run 目录名/结果文件名）；默认从模型 yaml 名自动推导")
    p.add_argument("--baseline-model", default=None,
                   help="基线模型 yaml；给出后每个 fold/seed 都与基线对比（不给则只训练）")
    p.add_argument("--baseline-run", default=None,
                   help="已有基线 run 目录（含 weights/best.pt）；给了就直接复用，不重新训练")
    p.add_argument("--train-baseline", action="store_true",
                   help="强制重新训练基线（默认优先复用同名 run）")

    # 模式
    p.add_argument("--resume", default=None, help="从 checkpoint 续训（weights/last.pt）")
    p.add_argument("--eval-only", action="store_true", help="只评估，不训练")
    p.add_argument("--weights", default=None, help="配合 --eval-only 使用：待评估权重路径")
    p.add_argument("--overwrite", action="store_true", help="删除同名 run 目录后重跑")
    p.add_argument("--dry-run", action="store_true", help="只构建模型并打印配置，不训练")
    return p.parse_args(argv)


# --------------------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------------------
def rel2abs(p: str | Path) -> str:
    """相对路径按项目根解析，绝对路径原样返回。"""
    q = Path(p)
    return str(q if q.is_absolute() else (ROOT / q).resolve())


def cache_value(v: str):
    v = str(v).lower()
    if v in {"none", "false", "0", ""}:
        return False
    return v


def parse_int_list(s: str) -> list[int]:
    return [int(x) for x in str(s).replace(" ", "").split(",") if x != ""]


def derive_tag(model_path: str) -> str:
    """从模型 yaml 名推导实验标签：yolo26-seg-P2P3Gate -> P2P3Gate；yolo26-seg -> baseline。"""
    stem = Path(model_path).stem
    for prefix in ("yolo26-seg-", "yolo26-", "yolo26n-seg", "yolo26-seg"):
        if stem.startswith(prefix) and len(stem) > len(prefix):
            return stem[len(prefix):].lstrip("-_")
    return stem


def parse_extra(items: list[str] | None) -> dict:
    """把 ['degrees=10', 'shear=5'] 解析成 {'degrees': 10.0, 'shear': 5.0}。"""
    out: dict = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--extra 参数格式应为 key=value，收到：{it}")
        k, v = it.split("=", 1)
        try:
            out[k.strip()] = float(v) if ("." in v or v.replace("-", "").isdigit() is False) else int(v)
        except ValueError:
            out[k.strip()] = v
    return out


def prepare_run_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise SystemExit(f"run 目录已存在：{path}\n换一个 --tag，或加 --overwrite")
        shutil.rmtree(path)


# --------------------------------------------------------------------------------------
# 训练 / 评估
# --------------------------------------------------------------------------------------
def make_train_args(args: argparse.Namespace, data_yaml: str, seed: int, name: str) -> dict:
    kw = {
        "data": data_yaml,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "cache": cache_value(args.cache),
        "seed": seed,
        "deterministic": args.deterministic,
        "amp": args.amp,
        "optimizer": args.optimizer,
        "patience": args.patience,
        "cos_lr": args.cos_lr,
        "close_mosaic": args.close_mosaic,
        "plots": True,
        "project": str(args.project_abs),
        "name": name,
        "exist_ok": False,
    }
    # 只在显式指定时覆盖，避免无意改动 ultralytics 默认超参
    if args.lr0 is not None:
        kw["lr0"] = args.lr0
    if args.momentum is not None:
        kw["momentum"] = args.momentum
    # 预训练权重只在模型是 yaml 时传入；传 none 表示从头训练
    if Path(args.model).suffix.lower() in {".yaml", ".yml"}:
        if str(args.pretrained).lower() not in {"none", "false", "0", ""}:
            kw["pretrained"] = args.pretrained
    kw.update(args.extra_args)
    return kw


def train_one(model_path: str, args: argparse.Namespace, data_yaml: str, seed: int,
              name: str) -> Path:
    run_dir = args.project_abs / name
    prepare_run_dir(run_dir, args.overwrite)
    model = YOLO(model_path)
    model.train(**make_train_args(args, data_yaml, seed, name))
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"训练结束但没有 best.pt：{best}")
    return best


def evaluate(weights: Path, args: argparse.Namespace, data_yaml: str, name: str) -> dict:
    model = YOLO(str(weights))
    metrics = model.val(
        data=data_yaml,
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


# --------------------------------------------------------------------------------------
# 打印
# --------------------------------------------------------------------------------------
def fmt(v: float) -> str:
    return f"{v:.4f}" if isinstance(v, (int, float)) and v == v else "—"


def print_compare(base: dict, other: dict, tag: str, fold: int, seed: int) -> None:
    print("\n" + "=" * 88)
    print(f"{tag} vs baseline（fold{fold} / seed{seed} / 同一 val 集）")
    print("=" * 88)
    print(f"{'指标':<18}{'baseline':>12}{tag[:12]:>12}{'Δ':>12}")
    for key, label in METRIC_KEYS:
        b, c = base[key], other[key]
        print(f"{label:<18}{fmt(b):>12}{fmt(c):>12}{c - b:>+12.4f}")

    print("\nper-class mask AP50 / AP50-95:")
    names = sorted(set(base["per_class"]) | set(other["per_class"]))
    print(f"{'class':<12}{'base AP50':>10}{'tag AP50':>11}{'Δ':>9}"
          f"{'base AP95':>10}{'tag AP95':>11}{'Δ':>9}".replace("tag", tag[:8]))
    for n in names:
        b = base["per_class"].get(n, {})
        c = other["per_class"].get(n, {})
        b50, c50 = b.get("AP50", float("nan")), c.get("AP50", float("nan"))
        b95, c95 = b.get("AP50_95", float("nan")), c.get("AP50_95", float("nan"))
        print(f"{n:<12}{fmt(b50):>10}{fmt(c50):>11}{c50 - b50:>+9.4f}"
              f"{fmt(b95):>10}{fmt(c95):>11}{c95 - b95:>+9.4f}")
    print("=" * 88)


def print_summary(rows: list[dict], tag: str) -> None:
    """多折/多种子结果汇总（mean ± std，以及相对基线的配对差值）。"""
    if len(rows) <= 1:
        return
    print("\n" + "#" * 88)
    print(f"汇总：{tag}（{len(rows)} 个 run）")
    print("#" * 88)
    print(f"{'指标':<18}{'mean':>10}{'std':>9}{'min':>10}{'max':>10}"
          f"{'baseline mean':>15}{'Δ mean':>10}")
    for key, label in METRIC_KEYS:
        vals = [r["model"][key] for r in rows if r["model"][key] == r["model"][key]]
        bvals = [r["baseline"][key] for r in rows
                 if r.get("baseline") and r["baseline"][key] == r["baseline"][key]]
        if not vals:
            continue
        line = (f"{label:<18}{statistics.mean(vals):>10.4f}"
                f"{(statistics.stdev(vals) if len(vals) > 1 else 0.0):>9.4f}"
                f"{min(vals):>10.4f}{max(vals):>10.4f}")
        if bvals:
            line += f"{statistics.mean(bvals):>15.4f}{statistics.mean(vals) - statistics.mean(bvals):>+10.4f}"
        print(line)
    per_run = "  ".join(f"f{r['fold']}s{r['seed']}={r['model']['mask_mAP50_95']:.4f}" for r in rows)
    print(f"\n每个 run 的 Mask mAP50-95：\n  {per_run}")
    print("#" * 88)
    if len(rows) < 3:
        print("提示：run 数 < 3 时 std 参考价值有限；判断“显著”建议至少 3 个种子并做配对比较。")


# --------------------------------------------------------------------------------------
# 基线权重获取
# --------------------------------------------------------------------------------------
def find_baseline_weights(args: argparse.Namespace, seed: int, fold: int,
                          data_yaml: str) -> Path | None:
    """优先复用已有基线权重；没有则返回 None（调用方决定是否训练）。"""
    if args.baseline_run:
        w = Path(rel2abs(args.baseline_run)) / "weights" / "best.pt"
        if not w.exists():
            raise SystemExit(f"--baseline-run 下没有 weights/best.pt：{w}")
        print(f"复用基线权重：{w}")
        return w
    if args.train_baseline:
        return None
    base_tag = args.tag or derive_tag(args.baseline_model)
    candidates = [
        args.project_abs / f"{base_tag}_fold{fold}_s{seed}" / "weights" / "best.pt",
        args.project_abs / f"baseline_fold{fold}_s{seed}" / "weights" / "best.pt",
    ]
    for c in candidates:
        if c.exists():
            print(f"复用已有基线：{c}")
            return c
    return None


# --------------------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # 路径与目录
    args.model = rel2abs(args.model)
    if args.baseline_model:
        args.baseline_model = rel2abs(args.baseline_model)
    if str(args.pretrained).lower() not in {"none", "false", "0", ""}:
        args.pretrained = rel2abs(args.pretrained)
    args.project_abs = Path(rel2abs(args.project))
    args.project_abs.mkdir(parents=True, exist_ok=True)
    args.extra_args = parse_extra(args.extra)
    tag = args.tag or derive_tag(args.model)
    args.tag = tag

    folds = parse_int_list(args.folds)
    seeds = parse_int_list(args.seeds)

    print(f"ultralytics : {ultralytics.__file__}  (v{ultralytics.__version__})")
    print(f"项目根      : {ROOT}")
    print(f"模型        : {args.model}")
    if args.baseline_model:
        print(f"基线模型    : {args.baseline_model}")
    print(f"实验标签    : {tag}")
    print(f"fold / seed : {folds} / {seeds}")
    print(f"epochs={args.epochs}  imgsz={args.imgsz}  batch={args.batch}  optimizer={args.optimizer}")
    if str(args.pretrained).lower() not in {"none", "false", "0", ""}:
        exists = Path(args.pretrained).exists()
        print(f"预训练权重  : {args.pretrained}  -> {'存在' if exists else '不存在!'}")

    # ---- 只评估 ----
    if args.eval_only:
        if not args.weights:
            raise SystemExit("--eval-only 需要同时提供 --weights")
        rows = []
        for fold in folds:
            data_yaml = rel2abs(args.data or f"ultralytics/cfg/datasets/maize_fold{fold}.yaml")
            m = evaluate(Path(rel2abs(args.weights)), args, data_yaml, f"val_{tag}_fold{fold}")
            rows.append({"fold": fold, "seed": seeds[0], "model": m, "baseline": None,
                         "data": data_yaml})
            for key, label in METRIC_KEYS:
                print(f"  fold{fold} {label}: {fmt(m[key])}")
        _dump(args, tag, rows, folds, seeds)
        return

    # ---- 断点续训 ----
    if args.resume:
        ckpt = rel2abs(args.resume)
        print(f"从 checkpoint 续训：{ckpt}")
        model = YOLO(ckpt)
        model.train(resume=True)
        print(f"续训结束，save_dir={model.trainer.save_dir}")
        return

    # ---- 构建检查（不训练也能发现 yaml/通道错误）----
    built = YOLO(args.model).model
    n_params = sum(p.numel() for p in built.parameters()) / 1e6
    print(f"模型参数量  : {n_params:.3f} M")
    layer_names = sorted({type(m).__name__ for m in built.modules()})
    print(f"模块种类    : {', '.join(layer_names)}")
    if args.dry_run:
        print("[dry-run] 只构建模型，不训练。")
        return

    # ---- 多折 × 多种子主循环 ----
    rows: list[dict] = []
    for fold in folds:
        data_yaml = rel2abs(args.data or f"ultralytics/cfg/datasets/maize_fold{fold}.yaml")
        print(f"\n数据        : {data_yaml}")
        for seed in seeds:
            run_name = f"{tag}_fold{fold}_s{seed}"
            print(f"\n{'·' * 88}\n▶ {run_name}\n{'·' * 88}")

            best = train_one(args.model, args, data_yaml, seed, run_name)
            print(f"训练完成，best 权重：{best}")
            model_metrics = evaluate(best, args, data_yaml, f"val_{run_name}")

            row = {"fold": fold, "seed": seed, "data": data_yaml,
                   "params_M": n_params, "model": model_metrics, "baseline": None}

            if args.baseline_model:
                base_best = find_baseline_weights(args, seed, fold, data_yaml)
                if base_best is None:
                    base_tag = derive_tag(args.baseline_model)
                    base_best = train_one(args.baseline_model, args, data_yaml, seed,
                                          f"{base_tag}_fold{fold}_s{seed}")
                base_metrics = evaluate(base_best, args, data_yaml,
                                        f"val_baseline_fold{fold}_s{seed}")
                row["baseline"] = base_metrics
                print_compare(base_metrics, model_metrics, tag, fold, seed)

            rows.append(row)

            run_json = args.project_abs / f"{run_name}_result.json"
            run_json.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"结果已保存：{run_json}")

    print_summary(rows, tag)
    _dump(args, tag, rows, folds, seeds)


def _dump(args: argparse.Namespace, tag: str, rows: list[dict],
          folds: list[int], seeds: list[int]) -> None:
    """把本次所有 run 汇总成一个 summary.json，便于直接进论文表格/画图。"""
    summary = {
        "tag": tag,
        "model": args.model,
        "baseline_model": args.baseline_model,
        "folds": folds,
        "seeds": seeds,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "optimizer": args.optimizer,
        "runs": rows,
        "aggregate": {},
    }
    for key, _ in METRIC_KEYS:
        vals = [r["model"][key] for r in rows if r["model"][key] == r["model"][key]]
        if not vals:
            continue
        entry = {"mean": statistics.mean(vals),
                 "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                 "min": min(vals), "max": max(vals)}
        bvals = [r["baseline"][key] for r in rows
                 if r.get("baseline") and r["baseline"][key] == r["baseline"][key]]
        if bvals:
            entry["baseline_mean"] = statistics.mean(bvals)
            entry["delta_mean"] = statistics.mean(vals) - statistics.mean(bvals)
        summary["aggregate"][key] = entry

    stamp = f"f{'-'.join(map(str, folds))}_s{'-'.join(map(str, seeds))}"
    out = args.project_abs / f"{tag}_{stamp}_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总已保存：{out}")


if __name__ == "__main__":
    main()
