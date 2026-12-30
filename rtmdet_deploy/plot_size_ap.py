#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""模型复杂度 vs AP50 关系图（论文用，风格与 plot_pr_curves.py 完全一致）。

样式：直接 from plot_pr_curves import setup_style / STYLE / LABELS / MODELS，
因此字体（DejaVu Serif）、字号、虚线网格、配色与 PR 曲线拼图逐项一致。

数据同源（均为已有产物，本脚本只读）：
  - Params (M) / GFLOPs:
      runs/test_eval/efficiency_6models/efficiency_6models.csv
      同场次基准，640x640，batch=1，fused params，GFLOPs = 2 x MACs
  - AP50 (All, 3-seed mean):
      runs/test_eval/seeds_3seed/full_metrics_mean_std_no_rtmdet.csv
      Ultralytics 官方验证器，随机种子 42 / 0 / 1 的均值

布局（2x2 主图）：
  行 = box-based / mask-based，列 = GFLOPs / Parameters(M)
  与参考论文的 (a)(b) detection / (c)(d) segmentation 分组逻辑对应，
  同时与 Table 4 / Table 5 的 box/mask 两套协议呼应。
每面板 6 个模型散点 + 权衡趋势虚线 + 内嵌精确数值表；共享底部图例。

输出：
  Size_AP50_6models.{png,pdf,svg}   2x2 主图（推荐）
  Size_AP50_1x4.{png,pdf,svg}      横排版，贴近参考图版式（无内嵌表）
  size_ap_data.csv                 绘图数据长表
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.lines import Line2D

from plot_pr_curves import setup_style, STYLE, LABELS, MODELS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "visualization/size_ap"
EFF = ROOT / "runs/test_eval/efficiency_6models/efficiency_6models.csv"
MET = ROOT / "runs/test_eval/seeds_3seed/full_metrics_mean_std_no_rtmdet.csv"

# 效率表 / 指标表里的模型名 -> MODELS 中的统一名
ALIAS = {
    "DAFE-YOLO": "DAFE-YOLO",
    "YOLO26n-seg": "YOLO26n-seg",
    "YOLOv8n-seg": "YOLOv8n-seg",
    "YOLO11n-seg": "YOLO11n-seg",
    "YOLOv5n-seg": "YOLOv5n-seg",
    "YOLO12n-seg": "YOLOv12n-seg",
}
MET_NAME = {
    "DAFE-YOLO": "DAFE-YOLO (Ours)",
    "YOLO26n-seg": "YOLO26n-seg (baseline)",
    "YOLOv8n-seg": "YOLOv8n-seg",
    "YOLO11n-seg": "YOLO11n-seg",
    "YOLOv5n-seg": "YOLOv5n-seg",
    "YOLOv12n-seg": "YOLOv12n-seg",
}
SHORT = {
    "DAFE-YOLO": "DAFE-YOLO (Ours)",
    "YOLO26n-seg": "YOLO26n",
    "YOLOv8n-seg": "YOLOv8n",
    "YOLO11n-seg": "YOLO11n",
    "YOLOv5n-seg": "YOLOv5n",
    "YOLOv12n-seg": "YOLOv12n",
}
MARKER = {
    "DAFE-YOLO": "o",
    "YOLO26n-seg": "o",
    "YOLOv8n-seg": "s",
    "YOLO11n-seg": "^",
    "YOLOv5n-seg": "D",
    "YOLOv12n-seg": "v",
}
# 表格行与图例的统一顺序（用户指定）
ORDER = ["DAFE-YOLO", "YOLO26n-seg", "YOLOv5n-seg",
         "YOLOv8n-seg", "YOLO11n-seg", "YOLOv12n-seg"]
XKEYS = ["GFLOPs", "Params (M)"]
TASKS = ["box", "mask"]
PANELS = [(t, x) for t in TASKS for x in XKEYS]
RANGE = {
    ("box", "GFLOPs"): ((6.0, 12.5), (80.0, 85.0), 1.0, 1.0),
    ("box", "Params (M)"): ((1.5, 3.6), (80.0, 85.0), 0.5, 1.0),
    ("mask", "GFLOPs"): ((6.0, 12.5), (79.0, 84.6), 1.0, 1.0),
    ("mask", "Params (M)"): ((1.5, 3.6), (79.0, 84.6), 0.5, 1.0),
}
XLABEL = {"GFLOPs": "GFLOPs", "Params (M)": "Parameters(M)"}
TITLE = {
    "box": "Box-based",
    "mask": "Mask-based",
}
# 内嵌表格统一放左上角：4 个面板在该区域均无数据点（见脚本校验输出）
TABLE_BBOX = (0.028, 0.525, 0.370, 0.405)
CANDIDATES = [
    (0, 9, "center", "bottom"), (0, -11, "center", "top"),
    (9, 3, "left", "bottom"), (-9, 3, "right", "bottom"),
    (9, -9, "left", "top"), (-9, -9, "right", "top"),
    (0, 15, "center", "bottom"), (0, -17, "center", "top"),
]
# Ours 优先放在点右侧，避免文字向左伸入左上角表格
OURS_CANDIDATES = [
    (9, 3, "left", "bottom"), (9, -9, "left", "top"),
    (0, 9, "center", "bottom"), (0, -11, "center", "top"),
    (-9, 3, "right", "bottom"), (0, 15, "center", "bottom"),
]


def load_data():
    eff = {}
    for r in csv.DictReader(EFF.open(encoding="utf-8-sig")):
        name = ALIAS[r["Model"]]
        eff[name] = dict(params=float(r["Params (M)"]), gflops=float(r["GFLOPs"]))
    met = {}
    for r in csv.DictReader(MET.open(encoding="utf-8-sig")):
        if r["scope"] == "all" and r["metric"] == "AP50":
            met[(r["model"], r["task"])] = float(r["mean"])
    data = {}
    for m in MODELS:
        data[m] = dict(
            params=eff[m]["params"],
            gflops=eff[m]["gflops"],
            box=met[(MET_NAME[m], "box")],
            mask=met[(MET_NAME[m], "mask")],
        )
    return data


def xval(d, xkey):
    return d["gflops"] if xkey == "GFLOPs" else d["params"]


def yval(d, task):
    return d[task]


def overlap(a, b):
    return not (a.x1 < b.x0 or b.x1 < a.x0 or a.y1 < b.y0 or b.y1 < a.y0)


def draw_inset_table(ax, data, task, xkey):
    """手绘横线表格，贴近参考图：横线分组、Model 与数值列之间一条竖线。"""
    x0, y0, w, h = TABLE_BBOX
    rows = ORDER
    n = len(rows) + 1
    rh = h / n
    col = [0.45, 0.28, 0.27]
    xb = [x0]
    for c in col:
        xb.append(xb[-1] + c * w)

    def line(y, lw=0.5, color="#666666"):
        ax.plot([x0, x0 + w], [y, y], transform=ax.transAxes,
                color=color, linewidth=lw, clip_on=False, zorder=8)

    # 表头与表底
    line(y0 + h, 1.0, "#333333")
    line(y0 + h - rh, 0.9, "#333333")
    line(y0, 0.9, "#333333")
    # 列间竖线（Model 与数值区分隔）
    ax.plot([xb[1], xb[1]], [y0, y0 + h], transform=ax.transAxes,
            color="#666666", linewidth=0.6, clip_on=False, zorder=8)

    head = ["Model", "GFLOPs" if xkey == "GFLOPs" else "Params", "AP50"]
    for j, s in enumerate(head):
        ax.text((xb[j] + xb[j + 1]) / 2, y0 + h - rh / 2, s,
                transform=ax.transAxes, ha="center", va="center",
                fontsize=7.2, fontweight="bold", color="#222222", zorder=9)
    for i, m in enumerate(rows):
        y = y0 + h - (i + 1.5) * rh
        if i < len(rows) - 1:
            line(y0 + h - (i + 2) * rh, 0.4, "#AAAAAA")
        cells = [SHORT[m] if m != "DAFE-YOLO" else "DAFE-YOLO",
                 "%.2f" % xval(data[m], xkey),
                 "%.2f" % yval(data[m], task)]
        ours = m == "DAFE-YOLO"
        for j, s in enumerate(cells):
            ax.text((xb[j] + xb[j + 1]) / 2 if j else x0 + 0.012 * w,
                    y, s, transform=ax.transAxes,
                    ha="center" if j else "left", va="center",
                    fontsize=7.0, fontweight="bold" if ours else "normal",
                    color=STYLE[m]["color"] if ours else "#333333", zorder=9)
    from matplotlib.transforms import Bbox
    return Bbox([[x0, y0], [x0 + w, y0 + h]]).transformed(ax.transAxes)


def draw_panel(fig, ax, data, task, xkey, letter, inset=True):
    (xlo, xhi), (ylo, yhi), sx, sy = RANGE[(task, xkey)]
    xs = [xval(data[m], xkey) for m in MODELS]
    ys = [yval(data[m], task) for m in MODELS]

    # 不画点之间的连接虚线（用户要求），仅保留散点、标注与网格
    order = np.argsort(xs)

    for m in MODELS:
        s = STYLE[m]
        ax.scatter([xs[MODELS.index(m)]], [ys[MODELS.index(m)]],
                   marker=MARKER[m], s=115 if m == "DAFE-YOLO" else 62,
                   color=s["color"], edgecolors="white", linewidths=0.9,
                   zorder=s["zorder"])

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks(np.arange(np.ceil(xlo / sx) * sx, xhi + 1e-6, sx))
    ax.set_yticks(np.arange(np.ceil(ylo / sy) * sy, yhi + 1e-6, sy))
    ax.grid(True, linestyle="--", linewidth=0.6, color="#C8C8C8", alpha=0.85)
    ax.set_axisbelow(True)
    ax.set_xlabel(XLABEL[xkey])
    ax.set_ylabel(r"$AP_{50}$(%s)" % ("box" if task == "box" else "mask"))
    ax.tick_params(direction="in", length=3)
    ax.set_title("(%s) %s" % (letter, TITLE[task]), pad=8)

    # 内嵌表格先画，其矩形作为初始避让区，保证标注不压表格
    placed = []
    if inset:
        placed.append(draw_inset_table(ax, data, task, xkey))
    # 点标注：候选位置自动避让，白底描边保证可读
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axwin = ax.get_window_extent(renderer=renderer)
    for i in order:
        m = MODELS[i]
        for dx, dy, ha, va in (OURS_CANDIDATES if m == "DAFE-YOLO" else CANDIDATES):
            t = ax.annotate(SHORT[m], (xs[i], ys[i]),
                            xytext=(dx, dy), textcoords="offset points",
                            ha=ha, va=va, fontsize=8.8,
                            fontweight="bold" if m == "DAFE-YOLO" else "normal",
                            color=STYLE[m]["color"], zorder=7)
            t.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])
            fig.canvas.draw()
            bb = t.get_window_extent(renderer=renderer)
            inside = (bb.x0 > axwin.x0 - 2 and bb.x1 < axwin.x1 + 2 and
                      bb.y0 > axwin.y0 - 2 and bb.y1 < axwin.y1 + 2)
            if inside and not any(overlap(bb, p) for p in placed):
                placed.append(bb)
                break
            t.remove()

    return len(placed) - (1 if inset else 0)


def shared_legend(fig, ncol=6):
    handles, labels = [], []
    for m in ORDER:
        s = STYLE[m]
        handles.append(Line2D([], [], color=s["color"], marker=MARKER[m],
                              linestyle="None", markersize=7.5,
                              markeredgecolor="white", label=LABELS[m]))
        labels.append(LABELS[m])
    fig.legend(handles, labels, loc="lower center", ncol=ncol,
               frameon=False, bbox_to_anchor=(0.5, 0.005),
               handlelength=1.2, columnspacing=1.8)


def save(fig, tag):
    for ext, dpi in (("png", 400), ("pdf", None), ("svg", None)):
        kw = dict(dpi=dpi) if dpi else {}
        fig.savefig(OUT / ("%s.%s" % (tag, ext)), bbox_inches="tight", **kw)
    plt.close(fig)
    print("SAVED %s.{png,pdf,svg}" % tag, flush=True)


def write_csv(data):
    p = OUT / "size_ap_data.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "params_M", "GFLOPs", "box_AP50", "mask_AP50"])
        for m in ORDER:
            d = data[m]
            w.writerow([m, "%.3f" % d["params"], "%.2f" % d["gflops"],
                        "%.4f" % d["box"], "%.4f" % d["mask"]])
    print("SAVED %s" % p, flush=True)


def main():
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()

    # 2x2 主图
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6), squeeze=False)
    tags = "abcd"
    for k, (task, xkey) in enumerate(PANELS):
        n = draw_panel(fig, axes[k // 2][k % 2], data, task, xkey, tags[k], inset=True)
        print("  panel (%s) %s/%s: %d labels placed" % (tags[k], task, xkey, n), flush=True)
    shared_legend(fig)
    fig.subplots_adjust(left=0.072, right=0.985, top=0.935, bottom=0.135,
                        wspace=0.24, hspace=0.34)
    save(fig, "Size_AP50_6models")

    # 1x4 横排版（贴近参考图版式，不嵌表格）
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.0), squeeze=False)
    for k, (task, xkey) in enumerate(PANELS):
        draw_panel(fig, axes[0][k], data, task, xkey, tags[k], inset=False)
    shared_legend(fig)
    fig.subplots_adjust(left=0.048, right=0.992, top=0.90, bottom=0.24,
                        wspace=0.30)
    save(fig, "Size_AP50_1x4")

    write_csv(data)
    print("DONE -> %s" % OUT, flush=True)


if __name__ == "__main__":
    main()
