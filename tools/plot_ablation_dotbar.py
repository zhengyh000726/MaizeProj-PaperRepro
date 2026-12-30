#!/usr/bin/env python
# -*- coding: utf-8 -*-
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_pr_curves import setup_style

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "visualization/ablation_dotbar"
SRC = ROOT / "runs/test_eval/seeds_3seed/ablation_mean_std_full.csv"

VARIANTS = ["Baseline", "+GSA-SPPF", "+C2PSCA", "DAFE-YOLO"]
VLABEL = {
    "Baseline": "Baseline",
    "+GSA-SPPF": "+GSA-SPPF",
    "+C2PSCA": "+C2PSCA",
    "DAFE-YOLO": "DAFE-YOLO (Ours)",
}
VCOLOR = {
    "Baseline": "#1A1A1A",
    "+GSA-SPPF": "#1F77B4",
    "+C2PSCA": "#D62728",
    "DAFE-YOLO": "#6A0DAD",
}
VMARKER = {
    "Baseline": "o",
    "+GSA-SPPF": "s",
    "+C2PSCA": "^",
    "DAFE-YOLO": "D",
}
METRICS = ["P", "R", "F1", "AP50", "AP50-95"]
MLABEL = ["Precision", "Recall", "F1 score", "AP50", "AP50\u201395"]
TASKS = ["box", "mask"]
SCOPES = ["all", "maize", "weed"]
SCOPE_TITLE = {"all": "All categories", "maize": "Maize seedlings", "weed": "Weeds"}
PANELS = [(t, s) for t in TASKS for s in SCOPES]
YRANGE = {
    "all": (55, 90, 5),
    "maize": (75, 100, 5),
    "weed": (35, 80, 5),
}
DX = 0.175


def load():
    d = {}
    for r in csv.DictReader(SRC.open(encoding="utf-8-sig")):
        d[(r["task"], r["scope"], r["variant"], r["metric"])] = (
            float(r["mean"]), float(r["std"]))
    return d


def draw_panel(ax, data, task, scope, letter, lollipop=True):
    ylo, yhi, step = YRANGE[scope]
    for gi, met in enumerate(METRICS):
        for vi, v in enumerate(VARIANTS):
            x = gi + (vi - 1.5) * DX
            y, e = data[(task, scope, v, met)]
            c = VCOLOR[v]
            if lollipop:
                ax.vlines(x, ylo, y, color=c, linewidth=1.05,
                          alpha=0.32, zorder=1)
            ax.errorbar([x], [y], yerr=[e], fmt="none", ecolor=c,
                        elinewidth=1.0, capsize=2.4, capthick=0.9,
                        alpha=0.95, zorder=3)
            ax.scatter([x], [y], marker=VMARKER[v],
                       s=44 if v == "DAFE-YOLO" else 26,
                       color=c, edgecolors="white", linewidths=0.65,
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
    for v in VARIANTS:
        handles.append(Line2D([], [], color=VCOLOR[v], marker=VMARKER[v],
                              linestyle="None", markersize=7.0,
                              markeredgecolor="white", label=VLABEL[v]))
        labels.append(VLABEL[v])
    fig.legend(handles, labels, loc="lower center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, 0.005),
               handlelength=1.2, columnspacing=2.2)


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
    data = load()
    missing = [(t, s, v, m) for t in TASKS for s in SCOPES
               for v in VARIANTS for m in METRICS if (t, s, v, m) not in data]
    if missing:
        raise SystemExit("missing %d records, first: %s" % (len(missing), missing[:3]))
    print("loaded %d records (expect %d)" %
          (len(data), len(TASKS) * len(SCOPES) * len(VARIANTS) * len(METRICS)), flush=True)
    make_figure(data, True, "Ablation_dotbar")
    make_figure(data, False, "Ablation_dotwhisker")
    with (OUT / "ablation_dotbar_data.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task", "scope", "metric", "variant", "mean", "std"])
        for (t, s, v, m), (y, e) in sorted(data.items()):
            w.writerow([t, s, m, v, "%.4f" % y, "%.4f" % e])
    print("DONE -> %s" % OUT, flush=True)


if __name__ == "__main__":
    main()
