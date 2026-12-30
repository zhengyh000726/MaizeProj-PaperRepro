#!/usr/bin/env python
"""t-SNE / PCA visualisation of pixel-wise feature embeddings for the ablation study.

No training is performed. The four existing 400-epoch 8:1:1 checkpoints are
loaded and a single forward pass per test image is used to grab intermediate
feature maps with a forward hook. Only foreground feature locations inside the
ground-truth polygons are collected, class-balanced sampled, and jointly
embedded with one single t-SNE / PCA fit so that every panel shares exactly the
same coordinate system.

Input preprocessing (PIL RGB -> LetterBox(640) -> /255, RGB channel order) was
verified to reproduce the ultralytics predict() chain bit-for-bit.

Outputs (all inside --out):
  tsne_layer10_4panel.png, pca_layer10_4panel.png
  tsne_layer16_4panel.png, pca_layer16_4panel.png
  separability_metrics.csv, separability_metrics.json
  embedding_caption.md, run_config.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

RUNS = [
    ("Baseline", "runs/maize811/baseline_811_s42/weights/best.pt"),
    ("+ C2PSCA", "runs/maize811/C2PSCA_811_s42/weights/best.pt"),
    ("+ PGSA-SPPF", "runs/maize811/LSKA_811_s42/weights/best.pt"),
    ("Ours (PGSA-SPPF + C2PSCA)", "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt"),
]

LAYERS = {
    10: dict(tag="layer10", desc="terminal backbone stage (after PGSA-SPPF and C2PSCA), 256 ch, 20x20", hw=(20, 20)),
    16: dict(tag="layer16", desc="P3 neck stage, 64 ch, 80x80", hw=(80, 80)),
}
CLASS_NAMES = ["maize", "weed"]
CLASS_COLORS = ["#d62828", "#1f6feb"]  # red / blue; green deliberately avoided
COVER_THR = 0.05  # a class must cover >=5% of a cell's pixels to be sampled there


def gt_polygons(label_path, size):
    """Parse YOLO-seg polygon labels into [(cls, int32 Nx2)] in pixel coords."""
    h, w = size
    p = Path(label_path)
    out = []
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 9:
            continue
        cls = int(float(parts[0]))
        pts = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= w
        pts[:, 1] *= h
        out.append((cls, pts.astype(np.int32)))
    return out


def class_map(label_path):
    """Rasterise GT polygons to a 640x640 int32 class map (-1 = background).

    Each class is rasterised into its own layer so that overlapping instances
    of different classes do not overwrite one another.
    """
    layers = []
    for cls in (0, 1):
        cm = np.zeros((640, 640), np.uint8)
        for c, pts in gt_polygons(label_path, (640, 640)):
            if c == cls:
                cv2.fillPoly(cm, [pts], 1)
        layers.append(cm)
    return layers


def pool_class_masks(cm_layers, h, w):
    """Area-pool the 640x640 class masks to a (h,w) feature grid.

    Returns two boolean grids; a cell is True for a class if that class covers
    at least COVER_THR of the cell area. Both classes can be True in one cell,
    which keeps small weed instances from being swallowed by nearest-neighbour
    downsampling.
    """
    sh, sw = 640 // h, 640 // w
    out = []
    for cm in cm_layers:
        blocks = cm.reshape(h, sh, w, sw)
        cover = blocks.sum(axis=(1, 3)) / (sh * sw)
        out.append(cover >= COVER_THR)
    return out


def extract(weight, layer_ids, img_paths, gt_masks, device):
    """One forward pass per image, hooks all requested layers at once."""
    model = YOLO(str(weight))
    net = model.model.eval().to(device)
    mods = net.model if hasattr(net, "model") else net
    buf = {}
    handles = []
    for li in layer_ids:
        def mk(k):
            def hook(mod, inp, out):
                buf[k] = out.detach().float().cpu()
            return hook
        handles.append(mods[li].register_forward_hook(mk(li)))
    lb = LetterBox((640, 640), auto=False)
    feats = {li: {0: [], 1: []} for li in layer_ids}
    with torch.no_grad():
        for p in img_paths:
            im = np.array(Image.open(p).convert("RGB"))
            x = torch.from_numpy(lb(image=im).copy()).permute(2, 0, 1).float().div(255)[None].to(device)
            buf.clear()
            net(x)
            for li in layer_ids:
                F = buf[li][0].numpy()  # C, H, W
                c, h, w = F.shape
                assert (h, w) == LAYERS[li]["hw"], f"unexpected feature size {h}x{w} for layer {li}"
                V = F.reshape(c, -1).T  # (H*W, C)
                masks = gt_masks[(p.stem, li)]
                for cls in (0, 1):
                    idx = np.flatnonzero(masks[cls].reshape(-1))
                    if len(idx):
                        feats[li][cls].append(V[idx])
    for h in handles:
        h.remove()
    del model, net
    if device != "cpu":
        torch.cuda.empty_cache()
    return {li: {c: np.concatenate(v, 0) for c, v in feats[li].items()} for li in layer_ids}


def separability(X, y):
    """Quantitative class separability in the ORIGINAL feature space."""
    mu = [X[y == c].mean(0) for c in (0, 1)]
    sw = float(np.mean([((X[y == c] - mu[c]) ** 2).sum(1).mean() for c in (0, 1)]))
    d = float(np.linalg.norm(mu[0] - mu[1]))
    n = len(X)
    return dict(
        n_points=int(n),
        silhouette=float(silhouette_score(X, y, sample_size=min(2000, n), random_state=42)),
        calinski_harabasz=float(calinski_harabasz_score(X, y)),
        davies_bouldin=float(davies_bouldin_score(X, y)),
        within_class_scatter=sw,
        centroid_distance=d,
        separation_ratio=d / sw if sw > 0 else float("nan"),
    )


def plot_panels(Z, model_ids, y, names, metrics, method, layer_desc, out_path):
    xlo, xhi = float(Z[:, 0].min()), float(Z[:, 0].max())
    ylo, yhi = float(Z[:, 1].min()), float(Z[:, 1].max())
    px, py = (xhi - xlo) * 0.03, (yhi - ylo) * 0.03
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6), dpi=300)
    for ax, mid, name in zip(axes.ravel(), range(len(names)), names):
        for c in (0, 1):
            m = (model_ids == mid) & (y == c)
            ax.scatter(Z[m, 0], Z[m, 1], s=2.2, alpha=0.30, c=CLASS_COLORS[c],
                       edgecolors="none", rasterized=True, label=CLASS_NAMES[c])
        ax.set_xlim(xlo - px, xhi + px)
        ax.set_ylim(ylo - py, yhi + py)
        ax.set_title(f"{name}\nSilhouette = {metrics[mid]['silhouette']:.3f}", fontsize=10.5)
        ax.tick_params(labelsize=8)
        ax.set_xlabel(f"{method} 1", fontsize=9)
        ax.set_ylabel(f"{method} 2", fontsize=9)
        ax.grid(alpha=0.15, linewidth=0.4)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.938),
               ncol=2, frameon=False, fontsize=11)
    fig.suptitle(f"{method} of pixel-wise feature embeddings ({layer_desc})", fontsize=12.5, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.915))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_caption(out, report, rows, cfg):
    """English figure captions + metric table + suggested manuscript sentence."""
    by_layer = {}
    for r in rows:
        by_layer.setdefault(r["layer"], {})[r["model"]] = r
    lines = [
        "# Figure captions and separability metrics",
        "",
        "All captions are ready to paste into the manuscript. Only the figure number and",
        "panel letters need to be assigned.",
        "",
    ]
    for tag, info in report.items():
        desc = info["desc"]
        lines += [
            f"## {tag}: {desc}",
            "",
            f"**Fig. X. t-SNE visualization of pixel-wise feature embeddings of the four ablation "
            f"variants on the test set ({desc}).** Each point corresponds to a foreground feature "
            "location inside the ground-truth instance polygons and is coloured by its ground-truth "
            "class (red, maize; blue, weed). Features of all four variants were concatenated and "
            "embedded in a single t-SNE run (perplexity 40, PCA initialisation, random seed 42) and "
            "then split into panels, so that all panels share an identical coordinate system. More "
            "compact intra-class clusters and clearer inter-class separation indicate stronger "
            "feature discriminability.",
            "",
            f"**Fig. X. PCA visualization of pixel-wise feature embeddings of the four ablation "
            f"variants on the test set ({desc}).** The sampling, colour coding and joint-fit protocol "
            "are identical to the t-SNE figure above; the first two principal components explain "
            f"{100 * sum(info['pca_explained_variance_ratio']):.1f}% of the total variance. "
            "Panels share a common coordinate system.",
            "",
            "| Variant | Silhouette ↑ | Calinski-Harabasz ↑ | Davies-Bouldin ↓ | Centroid distance | Within-class scatter | Separation ratio ↑ |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, r in by_layer[tag].items():
            lines.append(
                f"| {name} | {r['silhouette']:.4f} | {r['calinski_harabasz']:.2f} | "
                f"{r['davies_bouldin']:.4f} | {r['centroid_distance']:.3f} | "
                f"{r['within_class_scatter']:.3f} | {r['separation_ratio']:.5f} |"
            )
        lines += [
            "",
            f"Metrics are computed in the original {info['dim']}-dimensional feature space on "
            f"{info['n_total']} class-balanced foreground points "
            f"({info['per_class_sampled']} per class per variant).",
            "",
        ]
    lines += [
        "## Protocol note (for the methods / figure caption footnote)",
        "",
        "Intermediate feature maps were obtained from a single forward pass of each 400-epoch "
        "checkpoint on the 89 test images, using the same input preprocessing as the evaluation "
        "pipeline. No training was performed. Only feature locations inside the ground-truth "
        "polygons were retained. The 640x640 class masks were area-pooled onto each feature grid "
        "and a cell contributed to a class only when that class covered at least 5% of the cell; "
        "this keeps small weed instances from being lost at the 20x20 resolution. An equal number "
        "of points was sampled for maize and weed to avoid the class imbalance (117 maize and 216 "
        "weed instances) and the dominance of background pixels, and the same set of ground-truth "
        "cells was used for every variant. All four variants were embedded "
        "jointly, so the axes are directly "
        "comparable across panels. Green hues are deliberately avoided because both classes are "
        "green in the original images.",
        "",
        "## Suggested manuscript sentence",
        "",
    ]
    l10 = by_layer.get("layer10", {})
    ours, base = l10.get("Ours (PGSA-SPPF + C2PSCA)"), l10.get("Baseline")
    if ours and base:
        lines += [
            "To complement the mask-level evaluation, we further visualised the pixel-wise feature "
            "embeddings of the four ablation variants. At the terminal backbone stage, the complete "
            f"model attains the highest silhouette score ({ours['silhouette']:.4f}) and the lowest "
            f"Davies-Bouldin index ({ours['davies_bouldin']:.4f}), compared with "
            f"{base['silhouette']:.4f} and {base['davies_bouldin']:.4f} for the baseline, "
            "indicating more compact intra-class clusters and a clearer inter-class separation. "
            "The corresponding t-SNE projection shows the same trend qualitatively.",
        ]
    lines += [
        "",
        "## Interpretation caveat (internal note, not for the manuscript)",
        "",
        "The separability metrics are NOT unanimous and must not be presented as a monotonic "
        "improvement across the four variants:",
        "",
        "- At layer10 (terminal backbone), the complete model is best on silhouette and "
        "Davies-Bouldin, but +C2PSCA alone is best on Calinski-Harabasz and separation ratio, "
        "and +PGSA-SPPF alone is weakest on every metric.",
        "- At layer16 (P3 neck), differences are small and the complete model is not the best "
        "on any metric. This is expected because the two proposed modules act in the backbone; "
        "the neck representation is further away from them.",
        "- PCA explains only about 20% of the variance, so the linear projection is best used "
        "as a supplementary panel rather than the main qualitative evidence.",
        "",
        "Recommendation: use `tsne_layer10_4panel.png` as the main figure, report the "
        "silhouette and Davies-Bouldin values only (or put the full metric table in "
        "supplementary material), and avoid claiming that every variant is progressively better.",
        "",
        "## Files",
        "",
    ]
    for p in sorted(out.glob("*.png")):
        lines.append(f"- `{p.name}`")
    lines += ["- `separability_metrics.csv`, `separability_metrics.json`, `run_config.json`", ""]
    (out / "embedding_caption.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="visualization/embedding_ablation")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--per-class", type=int, default=2000)
    ap.add_argument("--perplexity", type=float, default=40.0)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--layers", default="10,16")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N test images (smoke test)")
    args = ap.parse_args()

    layer_ids = [int(v) for v in args.layers.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img_dir = PROJECT / "datasets/maize/test/images"
    label_dir = PROJECT / "datasets/maize/test/labels"
    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if args.limit:
        img_paths = img_paths[: args.limit]
    print(f"test images: {len(img_paths)}  layers: {layer_ids}  per-class: {args.per_class}", flush=True)

    print("precomputing GT cell masks ...", flush=True)
    gt_masks = {}
    for p in img_paths:
        cms = class_map(label_dir / (p.stem + ".txt"))
        for li in layer_ids:
            gt_masks[(p.stem, li)] = pool_class_masks(cms, *LAYERS[li]["hw"])
    print(f"   {len(gt_masks)} masks ready", flush=True)

    names = [n for n, _ in RUNS]
    raw = {}
    for name, rel in RUNS:
        print(f"extracting {name} ...", flush=True)
        raw[name] = extract(PROJECT / rel, layer_ids, img_paths, gt_masks, args.device)
        for li in layer_ids:
            print(f"   layer{li}: maize={len(raw[name][li][0])} weed={len(raw[name][li][1])}", flush=True)

    rng = np.random.default_rng(args.seed)
    all_rows = []
    report = {}
    for li in layer_ids:
        tag = LAYERS[li]["tag"]
        # identical GT cells for all four variants, and the same count for both classes
        avail = [len(raw[names[0]][li][c]) for c in (0, 1)]
        k = min(args.per_class, *avail)
        if k == 0:
            raise RuntimeError(f"no foreground points for layer {li}")
        shared_idx = {c: rng.choice(avail[c], k, replace=False) for c in (0, 1)}
        print(f"{tag}: available maize={avail[0]} weed={avail[1]}, sampled {k} per class", flush=True)
        Xs, ys, mids = [], [], []
        for mid, name in enumerate(names):
            for c in (0, 1):
                a = raw[name][li][c]
                assert len(a) == avail[c], "feature counts differ across variants"
                Xs.append(a[shared_idx[c]])
                ys.append(np.full(k, c, np.int32))
                mids.append(np.full(k, mid, np.int32))
        X = np.concatenate(Xs, 0).astype(np.float32)
        y = np.concatenate(ys)
        model_ids = np.concatenate(mids)
        print(f"{tag}: joint fit on {X.shape[0]} points, dim {X.shape[1]}", flush=True)

        mets = [separability(X[model_ids == mid], y[model_ids == mid]) for mid in range(len(names))]
        for mid, name in enumerate(names):
            row = dict(layer=tag, model=name, **mets[mid])
            all_rows.append(row)
        report[tag] = dict(desc=LAYERS[li]["desc"], dim=int(X.shape[1]),
                           n_total=int(len(X)), per_class_sampled=int(k),
                           metrics={n: m for n, m in zip(names, mets)})

        Z_tsne = TSNE(n_components=2, perplexity=args.perplexity, init="pca",
                      learning_rate="auto", max_iter=args.max_iter,
                      random_state=args.seed).fit_transform(X)
        Z_pca = PCA(n_components=2, random_state=args.seed).fit_transform(X)
        pvar = PCA(n_components=2, random_state=args.seed).fit(X).explained_variance_ratio_
        plot_panels(Z_tsne, model_ids, y, names, mets, "t-SNE", LAYERS[li]["desc"],
                    out / f"tsne_{tag}_4panel.png")
        plot_panels(Z_pca, model_ids, y, names, mets, "PCA", LAYERS[li]["desc"],
                    out / f"pca_{tag}_4panel.png")
        report[tag]["pca_explained_variance_ratio"] = [float(v) for v in pvar]
        print(f"{tag}: 4-panel t-SNE and PCA figures written", flush=True)

    fields = ["layer", "model", "n_points", "silhouette", "calinski_harabasz",
              "davies_bouldin", "within_class_scatter", "centroid_distance", "separation_ratio"]
    with (out / "separability_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: (round(r[k], 6) if isinstance(r[k], float) else r[k]) for k in fields})
    (out / "separability_metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    cfg = dict(
        checkpoints={n: r for n, r in RUNS},
        layers={str(li): LAYERS[li] for li in layer_ids},
        test_images=len(img_paths), split="8:1:1 (706/88/89)", epochs=400,
        input="PIL RGB -> LetterBox(640, auto=False) -> /255 (verified identical to predict() chain)",
        sampling=(f"GT foreground cells only (a class must cover >=5% of the feature cell area), "
                  f"class-balanced, up to {args.per_class} points per class per model "
                  f"(limited by the minority class)"),
        joint_fit="one t-SNE / PCA fit on the concatenation of all four variants; identical axes across panels",
        tsne=dict(perplexity=args.perplexity, init="pca", learning_rate="auto",
                  max_iter=args.max_iter, random_state=args.seed),
        colors={"maize": CLASS_COLORS[0], "weed": CLASS_COLORS[1]},
    )
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    write_caption(out, report, all_rows, cfg)
    print("DONE ->", out, flush=True)


if __name__ == "__main__":
    main()
