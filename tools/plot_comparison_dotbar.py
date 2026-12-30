#!/usr/bin/env python
# -*- coding: utf-8 -*-
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_pr_curves import setup_style, STYLE, MODELS, LABELS
from plot_size_ap import ORDER, MARKER, MET_NAME

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "visualization/comparison_dotbar"
SRC = ROOT / "runs/test_eval/seeds_3seed/full_metrics_mean_std_6models.csv"

METRICS = ["P", "R", "F1", "AP50", "AP50-95"]
MLABEL = ["Precision", "Recall", "F1 score", "AP50", "AP50\u201395"]
TASKS = ["box", "mask"]
SCOPES = ["all", "maize", "weed"]
SCOPE_TITLE = {"all": "All categories", "maize": "Maize seedlings", "weed": "Weeds"}
PANELS = [(t, s) for t in TASKS for s in SCOPES]
YRANGE = {
    "all": (50, 90, 5),
    "maize": (70, 100, 5),
    "weed": (35, 80, 5),
}
DX = 0.14


def load():
    d = {}
    for r in csv.DictReader(SRC.open(encoding="utf-8-sig")):
        d[(r["task"], r["scope"], r["model"], r["metric"])] = (
            float(r["mean"]), float(r["std"]))
    return d


def key(model, task, scope, metric):
    return (task, scope, MET_NAME[model], metric)


def draw_panel(ax, data, task, scope, letter, lollipop=True):
    ylo, yhi, step = YRANGE[scope]
    for gi, met in enumerate(METRICS):
        for vi, m in enumerate(ORDER):
            x = gi + (vi - (len(ORDER) - 1) / 2.0) * DX
            y, e = data[(task, scope, m, met)]
            c = STYLE[m]["color"]
            if lollipop:
                ax.vlines(x, ylo, y, color=c, linewidth=1.05,
                          alpha=0.32, zorder=1)
            ax.errorbar([x], [y], yerr=[e], fmt="none", ecolor=c,
                        elinewidth=1.0, capsize=2.0, capthick=0.9,
                        alpha=0.95, zorder=3)
            ax.scatter([x], [y], marker=MARKER[m],
                       s=38 if m == "DAFE-YOLO" else 22,
                       color=c, edgecolors="white", linewidths=0.6,
                       zorder=4)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels(MLABEL)
    ax.set_yticks(np.arange(np.ceil(ylo / step) * step, yhi + 1e-6, step))
    ax.grid(True, linestyle="--", linewidth=0.6, color="#C8C8C8", alpha=0.85)
    ax.set_axisbelow(True)
    ax.set_ylabel("Score (%)")
    ax.tick_params(direction="in", length=3)
    ax.set_title("(%s) %s / %s" % (
        letter, "Box-based" if task == "box" else "Mask-based",
        SCOPE_TITLE[scope]), pad=8)


def shared_legend(fig):
    handles, labels = [], []
    for m in ORDER:
        handles.append(Line2D([], [], color=STYLE[m]["color"], marker=MARKER[m],
                              linestyle="None", markersize=7.0,
                              markeredgecolor="white", label=LABELS[m]))
        labels.append(LABELS[m])
    fig.legend(handles, labels, loc="lower center", ncol=6,
               frameon=False, bbox_to_anchor=(0.5, 0.005),
               handlelength=1.2, columnspacing=1.6)


def save(fig, tag):
    for ext, dpi in (("png", 400), ("pdf", None), ("svg", None)):
        kw = dict(dpi=dpi) if dpi else {}
        fig.savefig(OUT / ("%s.%s" % (tag, ext)), bbox_inches="tight", **kw)
    plt.close(fig)
    print("SAVED %s.{png,pdf,svg}" % tag, flush=True)


def make_figure(data, lollipop, tag):
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), squeeze=False)
    tags = "abcdef"
    for k, (task, scope) in enumerate(PANELS):
        draw_panel(axes[k // 3][k % 3], data, task, scope, tags[k],
                   lollipop=lollipop)
    shared_legend(fig)
    fig.subplots_adjust(left=0.062, right=0.988, top=0.945, bottom=0.135,
                        wspace=0.26, hspace=0.34)
    save(fig, tag)


def main():
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load()
    data = {}
    for t in TASKS:
        for s in SCOPES:
            for m in ORDER:
                for met in METRICS:
                    k = key(m, t, s, met)
                    if k not in raw:
                        raise SystemExit("missing record: %s" % (k,))
                    data[(t, s, m, met)] = raw[k]
    expect = len(TASKS) * len(SCOPES) * len(ORDER) * len(METRICS)
    print("loaded %d records (expect %d), source rows %d" %
          (len(data), expect, len(raw)), flush=True)
    bad = []
    for (t, s, m, met), (y, e) in data.items():
        ylo, yhi, _ = YRANGE[s]
        if y - e < ylo - 1e-6 or y + e > yhi + 1e-6:
            bad.append((t, s, m, met, round(y - e, 2), round(y + e, 2)))
    if bad:
        raise SystemExit("out of y-range: %s" % bad[:5])
    for s in SCOPES:
        vals = [(y - e, y + e) for (t, sc, m, met), (y, e) in data.items() if sc == s]
        print("  scope %-5s y-range [%.2f, %.2f] within %s" %
              (s, min(v[0] for v in vals), max(v[1] for v in vals), YRANGE[s][:2]),
              flush=True)
    make_figure(data, True, "Comparison_dotbar")
    make_figure(data, False, "Comparison_dotwhisker")
    with (OUT / "comparison_dotbar_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task", "scope", "metric", "model", "mean", "std"])
        for m in ORDER:
            for t in TASKS:
                for s in SCOPES:
                    for met in METRICS:
                        y, e = data[(t, s, m, met)]
                        w.writerow([t, s, met, m, "%.4f" % y, "%.4f" % e])
    print("DONE -> %s" % OUT, flush=True)


if __name__ == "__main__":
    main()
