#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多类别 PR 曲线拼图（论文用）。

数据来自 export_pr_curves.py 导出的 Ultralytics 官方 prec_values，
即 101 点插值后在 1000 点 recall 网格上的单调 precision 包络。

布局思路（参考单类别论文的 (a) box / (b) mask 双图，扩展到两个类别）：
  行 = box-based / mask-based 两套协议
  列 = All / Maize / Weed 三个类别口径
  每个子图 6 条模型曲线，统一配色线型、统一坐标、共享图例
这样 6 个面板与 Table 4 / Table 5 的 box/mask × All/Maize/Weed 维度一一对应，
读者可以直接把表格里的 AP50 与对应曲线下面积对上，也不会出现
6 模型 × 3 类别 = 18 条曲线挤在一张图里的问题。

输出：
  PR_curves_6models.{png,pdf,svg}   2x3 主图（推荐）
  PR_curves_2x2.{png,pdf,svg}      2x2 精简版（只画两个类别，适合双栏）
  PR_curves_zoom.{png,pdf,svg}     2x3 高分区放大版（贴近参考论文的截断风格）
  pr_curves_s42.csv                曲线长表，便于复现
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "visualization/pr_curves"
DATA = OUT / "data/pr_curves_s42.json"

MODELS = ["DAFE-YOLO", "YOLO26n-seg", "YOLOv8n-seg",
          "YOLO11n-seg", "YOLOv5n-seg", "YOLOv12n-seg"]
LABELS = {
    "DAFE-YOLO": "DAFE-YOLO (Ours)",
    "YOLO26n-seg": "YOLO26n-seg",
    "YOLOv8n-seg": "YOLOv8n-seg",
    "YOLO11n-seg": "YOLO11n-seg",
    "YOLOv5n-seg": "YOLOv5n-seg",
    "YOLOv12n-seg": "YOLOv12n-seg",
}
STYLE = {
    "DAFE-YOLO":    dict(color="#6A0DAD", lw=2.3, ls="-", zorder=6),
    "YOLO26n-seg":  dict(color="#1A1A1A", lw=1.45, ls="-", zorder=5),
    "YOLOv8n-seg":  dict(color="#1F77B4", lw=1.45, ls="--", zorder=4),
    "YOLO11n-seg":  dict(color="#D62728", lw=1.45, ls="-.", zorder=4),
    "YOLOv5n-seg":  dict(color="#2CA02C", lw=1.45, ls=":", zorder=4),
    "YOLOv12n-seg": dict(color="#FF7F0E", lw=1.45, ls=(0, (4, 1, 1, 1)), zorder=4),
}
TASKS = ["box", "mask"]
SCOPES = ["all", "maize", "weed"]
SCOPE_TITLE = {"all": "All categories", "maize": "Maize seedlings", "weed": "Weeds"}
AX_TASK = {"box": ("R(box)", "P(box)"), "mask": ("R(mask)", "P(mask)")}

# zoom 版按「类别列」统一坐标（同一列 box/mask 共用），既贴近参考论文的
# 高分区放大风格，又保证同一列上下两图可直接对照、面板之间仍然整齐。
ZOOM_RANGE = {
    "all":   ((0.50, 1.00), (0.50, 1.00), 0.10, 0.10),
    "maize": ((0.80, 1.00), (0.90, 1.00), 0.05, 0.05),
    "weed":  ((0.40, 1.00), (0.45, 1.00), 0.10, 0.10),
}
SEEDS = ["42", "0", "1"]


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Liberation Serif"],
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10.5,
        "axes.linewidth": 1.0,
        "mathtext.default": "regular",
    })


def curve(models, model, task, scope):
    d = models[model][task]
    px = np.asarray(d["px"], dtype=float)
    pv = np.asarray(d["prec_values"], dtype=float)
    idx = list(d["ap_class_index"])
    if scope == "all":
        return px, pv.mean(axis=0)
    cid = 0 if scope == "maize" else 1
    return px, pv[idx.index(cid)]


def draw_panel(ax, models, task, scope, zoom=False):
    xs, ys = [], []
    for m in MODELS:
        x, y = curve(models, m, task, scope)
        s = STYLE[m]
        ax.plot(x, y, label=LABELS[m], color=s["color"],
                linewidth=s["lw"], linestyle=s["ls"], zorder=s["zorder"])
        xs.append(x)
        ys.append(y)
    if zoom:
        (xlo, xhi), (ylo, yhi), step_x, step_y = ZOOM_RANGE[scope]
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
    else:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        step_x = step_y = 0.2
    lo_x, hi_x = ax.get_xlim()
    lo_y, hi_y = ax.get_ylim()
    ax.set_xticks(np.arange(np.ceil(lo_x / step_x) * step_x, hi_x + 1e-6, step_x))
    ax.set_yticks(np.arange(np.ceil(lo_y / step_y) * step_y, hi_y + 1e-6, step_y))
    ax.grid(True, linestyle="--", linewidth=0.6, color="#C8C8C8", alpha=0.85)
    ax.set_axisbelow(True)
    xlab, ylab = AX_TASK[task]
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.tick_params(direction="in", length=3)


def shared_legend(fig):
    from matplotlib.lines import Line2D
    handles, labels = [], []
    for m in MODELS:
        s = STYLE[m]
        handles.append(Line2D([], [], color=s["color"], linewidth=s["lw"],
                              linestyle=s["ls"], label=LABELS[m]))
        labels.append(LABELS[m])
    fig.legend(handles, labels, loc="lower center", ncol=6,
               frameon=False, bbox_to_anchor=(0.5, 0.005),
               handlelength=3.0, columnspacing=1.6)


def load_seed(seed):
    p = OUT / ("data/pr_curves_s%s.json" % seed)
    return json.loads(p.read_text(encoding="utf-8"))["models"]


def aggregate_mean(seeds):
    """3 个种子的 prec_values 在相同 1000 点 recall 网格上直接平均。

    得到与单 seed json 同结构的 models dict，make_figure / curve 可直接复用。
    ap 同样取 3 seed 均值，便于与表格 mean 口径核对。
    """
    all_s = [load_seed(s) for s in seeds]
    out = {}
    for m in MODELS:
        out[m] = {}
        for t in TASKS:
            base = all_s[0][m][t]
            d = {k: v for k, v in base.items() if k not in ("prec_values", "ap")}
            d["prec_values"] = np.mean(
                [np.asarray(s[m][t]["prec_values"], dtype=float) for s in all_s], axis=0).tolist()
            d["ap"] = np.mean(
                [np.asarray(s[m][t]["ap"], dtype=float) for s in all_s], axis=0).tolist()
            out[m][t] = d
    return out


def make_figure(models, layout, zoom=False, tag="PR_curves_6models"):
    if layout == "2x3":
        nrows, ncols, combos = 2, 3, [(t, s) for t in TASKS for s in SCOPES]
        figsize = (15.0, 8.6)
    else:
        nrows, ncols, combos = 2, 2, [(t, s) for t in TASKS for s in ("maize", "weed")]
        figsize = (11.0, 8.6)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    tags = "abcdef"
    for k, (task, scope) in enumerate(combos):
        ax = axes[k // ncols][k % ncols]
        draw_panel(ax, models, task, scope, zoom=zoom)
        ax.set_title("(%s) %s" % (tags[k], SCOPE_TITLE[scope]), pad=8)
    shared_legend(fig)
    fig.subplots_adjust(left=0.062, right=0.988, top=0.945, bottom=0.135,
                        wspace=0.26, hspace=0.34)
    for ext, dpi in (("png", 400), ("pdf", None), ("svg", None)):
        kw = dict(dpi=dpi) if dpi else {}
        fig.savefig(OUT / ("%s.%s" % (tag, ext)), bbox_inches="tight", **kw)
    plt.close(fig)
    print("SAVED %s.{png,pdf,svg} layout=%s zoom=%s" % (tag, layout, zoom), flush=True)


def write_long_csv(models, name="pr_curves_s42.csv"):
    p = OUT / name
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "task", "scope", "recall", "precision", "ap50"])
        for m in MODELS:
            for t in TASKS:
                for s in SCOPES:
                    x, y = curve(models, m, t, s)
                    ap = np.asarray(models[m][t]["ap"])[:, 0]
                    a = (ap.mean() if s == "all" else
                         ap[list(models[m][t]["ap_class_index"]).index(0 if s == "maize" else 1)])
                    for xx, yy in zip(x, y):
                        w.writerow([m, t, s, "%.6f" % xx, "%.6f" % yy, "%.6f" % a])
    print("SAVED %s" % p, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-zoom", action="store_true")
    args = ap.parse_args()
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    models = load_seed("42")
    missing = [m for m in MODELS if m not in models]
    if missing:
        raise SystemExit("missing models in %s: %s" % (DATA, missing))
    make_figure(models, "2x3", zoom=False, tag="PR_curves_6models")
    make_figure(models, "2x2", zoom=False, tag="PR_curves_2x2")
    if not args.skip_zoom:
        make_figure(models, "2x3", zoom=True, tag="PR_curves_zoom")
    write_long_csv(models)

    if all((OUT / ("data/pr_curves_s%s.json" % s)).exists() for s in SEEDS):
        mean_models = aggregate_mean(SEEDS)
        make_figure(mean_models, "2x3", zoom=False, tag="PR_curves_mean_6models")
        make_figure(mean_models, "2x3", zoom=True, tag="PR_curves_mean_zoom")
        make_figure(mean_models, "2x2", zoom=False, tag="PR_curves_mean_2x2")
        write_long_csv(mean_models, "pr_curves_mean.csv")
        # 均值曲线积分的 AP50 与表格 mean 列核对
        rows = list(csv.DictReader((ROOT / "runs/test_eval/seeds_3seed/"
                                   "full_metrics_mean_std_no_rtmdet.csv").open(encoding="utf-8-sig")))
        tab = {(r["task"], r["scope"], r["model"], r["metric"]): float(r["mean"])
               for r in rows}
        NAME = {"DAFE-YOLO": "DAFE-YOLO (Ours)", "YOLO26n-seg": "YOLO26n-seg (baseline)",
                "YOLOv8n-seg": "YOLOv8n-seg", "YOLO11n-seg": "YOLO11n-seg",
                "YOLOv5n-seg": "YOLOv5n-seg", "YOLOv12n-seg": "YOLOv12n-seg"}
        worst, n = 0.0, 0
        for t in TASKS:
            for s in SCOPES:
                for m in MODELS:
                    ap_ = np.asarray(mean_models[m][t]["ap"])[:, 0]
                    a = (ap_.mean() if s == "all" else
                         ap_[list(mean_models[m][t]["ap_class_index"]).index(0 if s == "maize" else 1)]) * 100
                    d = abs(a - tab[(t, s, NAME[m], "AP50")])
                    worst, n = max(worst, d), n + 1
        print("MEAN AP50 vs table mean: %d items, max abs diff %.4f pp" % (n, worst), flush=True)
    print("DONE -> %s" % OUT, flush=True)


if __name__ == "__main__":
    main()
