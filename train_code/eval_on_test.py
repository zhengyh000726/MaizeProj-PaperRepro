#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import sys
from glob import glob
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from ultralytics import YOLO  # noqa: E402

TASKS = ("box", "mask")
CLASSES = ("all", "maize", "weed")
METRICS = ("P", "R", "mAP50", "mAP50-95")


def parse_args():
    p = argparse.ArgumentParser(
        description="在 test 集上评估 best.pt（多权重对比）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--weights", nargs="+", required=True,
                   help="权重路径 / run 目录 / 通配符，可给多个")
    p.add_argument("--data-root", default=str(PROJECT / "datasets" / "maize"),
                   help="数据集根目录（含 test/images、test/labels）")
    p.add_argument("--split", default="test", choices=["test", "valid"],
                   help="评估哪个子目录")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--conf", type=float, default=0.001,
                   help="评估用 conf 阈值（算 mAP 建议保持 0.001）")
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU")
    p.add_argument("--names", default="maize,weed", help="类别名，逗号分隔")
    p.add_argument("--out", default=str(PROJECT / "runs" / "test_eval"),
                   help="结果输出目录")
    p.add_argument("--tag", default="", help="输出子目录名")
    p.add_argument("--plots", action="store_true",
                   help="保存 PR 曲线、混淆矩阵、验证预测图")
    return p.parse_args()


def resolve_weights(raw: list[str]) -> list[Path]:
    found = []
    for item in raw:
        s = str(item)
        if any(ch in s for ch in "*?["):
            hits = sorted(glob(s))
            if not hits:
                print(f"[warn] 通配符无匹配：{s}")
            for h in hits:
                found.extend(resolve_weights([h]))
            continue
        p = Path(s)
        if not p.is_absolute():
            p = PROJECT / p
        p = p.resolve()
        if p.is_dir():
            cand = p / "weights" / "best.pt"
            if cand.exists():
                found.append(cand)
            else:
                found.extend(sorted(p.glob("*/weights/best.pt")))
        elif p.is_file():
            if p.suffix.lower() != ".pt":
                continue
            found.append(p)
        else:
            print(f"[warn] 路径不存在：{p}")
    seen, out = set(), []
    for p in found:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def run_name_of(wp: Path) -> str:
    return wp.parent.parent.name if wp.parent.name == "weights" else f"{wp.parent.name}_{wp.stem}"


def trained_epochs(wp: Path):
    csv_f = wp.parent.parent / "results.csv"
    if not csv_f.exists():
        return None
    try:
        lines = [ln for ln in csv_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return int(float(lines[-1].split(",")[0])) if len(lines) > 1 else None
    except Exception:
        return None


def list_images(img_dir: Path) -> list[Path]:
    if not img_dir.is_dir():
        raise SystemExit(f"找不到图像目录：{img_dir}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    return sorted(p for p in img_dir.iterdir() if p.suffix.lower() in exts)


def write_yaml(img_dir: Path, names: list[str], dst: Path) -> Path:
    body = (
        f"path: {img_dir.parent.as_posix()}\n"
        f"train: {img_dir.as_posix()}\n"
        f"val: {img_dir.as_posix()}\n"
        f"nc: {len(names)}\n"
        f"names: {names}\n"
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(body, encoding="utf-8")
    return dst


def extract(result) -> dict:
    rec = {}
    for task in TASKS:
        obj = getattr(result, "seg" if task == "mask" else "box", None)
        if obj is None:
            continue
        rec[task] = {"all": {"P": float(obj.mp), "R": float(obj.mr),
                             "mAP50": float(obj.map50), "mAP50-95": float(obj.map)}}
        for i, cname in enumerate(result.names.values()):
            rec[task][cname] = {"P": float(obj.p[i]), "R": float(obj.r[i]),
                                "mAP50": float(obj.ap50[i]),
                                "mAP50-95": float(obj.ap[i].mean())}
    return rec


def main():
    args = parse_args()
    data_root = Path(args.data_root).resolve()
    names = [s.strip() for s in args.names.split(",") if s.strip()]
    img_dir = data_root / args.split / "images"

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT / out_dir
    out_dir = out_dir.resolve()
    if args.tag:
        out_dir /= args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = list_images(img_dir)
    yaml_file = write_yaml(img_dir, names, out_dir / "data" / f"{args.split}.yaml")
    print(f"[data] {img_dir}  共 {len(imgs)} 张")
    print(f"[data] yaml: {yaml_file}")

    weights = resolve_weights(args.weights)
    if not weights:
        raise SystemExit("没有解析到任何权重文件")
    print(f"[eval] 待评估权重 {len(weights)} 个\n")

    rows, long_rows = [], []
    for i, wp in enumerate(weights, 1):
        run = run_name_of(wp)
        print(f"[{i}/{len(weights)}] {run}")

        model = YOLO(str(wp))
        kw = dict(data=str(yaml_file), split="val", imgsz=args.imgsz, batch=args.batch,
                  workers=args.workers, conf=args.conf, iou=args.iou,
                  plots=args.plots, verbose=False,
                  project=str(out_dir / "runs"), name=run, exist_ok=True)
        try:
            result = model.val(device=args.device, **kw)
        except (NotImplementedError, RuntimeError) as e:
            if args.device == "cpu":
                raise
            print(f"[warn] device={args.device} 不可用（{type(e).__name__}），改用 CPU")
            result = model.val(device="cpu", **kw)
        rec = extract(result)
        nparam = round(sum(p.numel() for p in model.model.parameters()) / 1e6, 3)

        row = {"run": run, "weight": str(wp), "n_images": len(imgs),
               "params_M": nparam, "epochs": trained_epochs(wp)}
        for task in TASKS:
            for cls in CLASSES:
                d = rec.get(task, {}).get(cls)
                if not d:
                    continue
                for mk in METRICS:
                    row[f"{task}_{cls}_{mk}"] = round(d[mk] * 100, 2)
        rows.append(row)
        for task in TASKS:
            for cls in CLASSES:
                if cls in rec.get(task, {}):
                    for mk in METRICS:
                        long_rows.append({"run": run, "Task": task, "Class": cls,
                                          "Metric": mk,
                                          "value_pct": round(rec[task][cls][mk] * 100, 2)})

    def cell(v, fmt="{:.2f}"):
        if isinstance(v, bool) or v is None:
            return "-"
        if isinstance(v, int):
            return str(v)
        return fmt.format(v) if isinstance(v, float) else "-"

    def print_table(cols, title, w_col=11):
        w_run = 34
        total = w_run + w_col * len(cols)
        print(f"\n{title}")
        print("=" * total)
        print(f"{'run':{w_run}s}" + "".join(f"{t:>{w_col}s}" for _, t in cols))
        print("-" * total)
        for r in rows:
            print(f"{r['run'][:w_run - 1]:{w_run}s}"
                  + "".join(f"{cell(r.get(k)):>{w_col}s}" for k, _ in cols))
        print("=" * total)

    print_table([(f"box_all_{m}", t) for m, t in
                 (("mAP50", "Box m50"), ("mAP50-95", "Box 50-95"))]
                + [(f"mask_all_{m}", t) for m, t in
                   (("mAP50", "Mask m50"), ("mAP50-95", "Mask 50-95"))]
                + [("params_M", "Params"), ("epochs", "Epoch")],
                "【总览 all 类】")

    tag = {"maize": "ma", "weed": "wd"}
    cols2 = []
    for task in TASKS:
        for cls in ("maize", "weed"):
            cols2 += [(f"{task}_{cls}_mAP50", f"{task.title()} {tag[cls]} m50"),
                      (f"{task}_{cls}_mAP50-95", f"{task.title()} {tag[cls]} 50-95")]
    print_table(cols2, "【分项 maize / weed】（ma=maize, wd=weed）", w_col=14)

    vals = [r["mask_mAP50-95"] for r in rows if "mask_mAP50-95" in r]
    if len(vals) >= 2:
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
        print(f"\n[mask mAP50-95] 均值 {mean:.2f} 标准差 {std:.2f} "
              f"范围 {min(vals):.2f} ~ {max(vals):.2f}")
        eps = {r["run"]: r["epochs"] for r in rows if isinstance(r["epochs"], int)}
        if eps:
            thr = max(20, 0.25 * max(eps.values()))
            stubs = {k: v for k, v in eps.items() if v < thr}
            if stubs:
                print(f"[warn] 以下 run 训练轮数异常少（< {thr:.0f} 轮），权重基本没收敛，指标不可比：")
                for k, v in stubs.items():
                    print(f"  {k}: 仅 {v} 轮")

    csv_path = out_dir / "test_eval_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    long_path = out_dir / "test_eval_per_class.csv"
    with open(long_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["run", "Task", "Class", "Metric", "value_pct"])
        w.writeheader()
        w.writerows(long_rows)

    json_path = out_dir / "test_eval.json"
    json_path.write_text(
        json.dumps({"args": vars(args), "split": args.split, "n_images": len(imgs),
                    "rows": rows, "per_class": long_rows}, indent=1, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n[out] {csv_path}")
    print(f"[out] {long_path}")
    print(f"[out] {json_path}")


if __name__ == "__main__":
    main()
