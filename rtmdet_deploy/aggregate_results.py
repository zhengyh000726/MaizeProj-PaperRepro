# -*- coding: utf-8 -*-
"""
汇总对比实验：RTMDet-Ins-Tiny vs YOLO 基线
=========================================
读取 runs/unified_eval/*.json（统一 pycocotools 口径），输出:
  comparison_table.csv / comparison_table.md / comparison_bar.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path.home() / "MaizeProj" / "runs" / "unified_eval"
RTMDET_PARAMS = 5.615

MODELS = [
    ("rtmdet-ins-tiny_test.json", "RTMDet-Ins-Tiny", RTMDET_PARAMS),
    ("yolov8n-seg_test.json", "YOLOv8n-seg", None),
    ("yolo11n-seg_test.json", "YOLO11n-seg", None),
]


def load(fn):
    p = BASE / fn
    if not p.exists():
        print("[跳过] 缺少", p)
        return None
    return json.loads(p.read_text())


def get(d, *keys, default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default


def main():
    rows = []
    for fn, label, params in MODELS:
        d = load(fn)
        if d is None:
            continue
        rows.append({
            "model": label,
            "params_M": params if params else get(d, "params_M", "params", default=0.0),
            "mask_mAP50_95": get(d, "mAP50-95", "mask_mAP50_95"),
            "mask_mAP50": get(d, "mAP50", "mask_mAP50"),
            "mask_AR100": get(d, "AR100", "mask_AR100"),
            "mask_P": get(d, "P_conf", "mask_P"),
            "mask_R": get(d, "R_conf", "mask_R"),
        })

    if not rows:
        print("没有可汇总的结果")
        return

    hdr = ["model", "params_M", "mask_mAP50_95", "mask_mAP50", "mask_AR100", "mask_P", "mask_R"]
    # CSV
    lines = [",".join(hdr)]
    for r in rows:
        lines.append(",".join(
            "{:.3f}".format(r[h]) if isinstance(r[h], float) else str(r[h]) for h in hdr))
    (BASE / "comparison_table.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Markdown
    md = ["| 模型 | 参数量(M) | mask mAP@50-95 | mask mAP@50 | mask AR@100 | P | R |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| {} | {:.3f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} |".format(
            r["model"], r["params_M"], r["mask_mAP50_95"] * 100,
            r["mask_mAP50"] * 100, r["mask_AR100"] * 100,
            r["mask_P"] * 100, r["mask_R"] * 100))
    (BASE / "comparison_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    # 柱状图
    names = [r["model"] for r in rows]
    x = range(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    ax.bar([i - w / 2 for i in x], [r["mask_mAP50_95"] * 100 for r in rows],
           w, label="mask mAP@50-95", color="#4C78A8")
    ax.bar([i + w / 2 for i in x], [r["mask_mAP50"] * 100 for r in rows],
           w, label="mask mAP@50", color="#F58518")
    for i, r in enumerate(rows):
        ax.text(i - w / 2, r["mask_mAP50_95"] * 100 + 0.8,
                "{:.1f}".format(r["mask_mAP50_95"] * 100), ha="center", fontsize=8)
        ax.text(i + w / 2, r["mask_mAP50"] * 100 + 0.8,
                "{:.1f}".format(r["mask_mAP50"] * 100), ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("AP (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Instance segmentation on maize test set (89 images)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(BASE / "comparison_bar.png")
    print("\n已保存:", BASE / "comparison_table.csv", "| comparison_table.md | comparison_bar.png")


if __name__ == "__main__":
    main()
