# -*- coding: utf-8 -*-
"""从 LayerCAM 热力图生成 7 面板对比 grid + HTML 报告（含定量汇总）。

    cd ~/MaizeProj
    python rtmdet_deploy/make_layercam_report.py \
        --root visualization/layercam/overall \
        --images datasets/maize/test/images \
        --labels datasets/maize/test/labels \
        --out visualization/layercam
"""
import argparse
import base64
import csv
import io
import json
import statistics as st
from pathlib import Path

from PIL import Image, ImageDraw

PANELS = ["Original", "YOLOv5n-seg", "YOLOv8n-seg", "YOLO11n-seg",
          "YOLOv12n-seg", "YOLO26n-seg", "DAFE-YOLO (Ours)"]
LABEL_BAR = 30
PANEL_H = 360
EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def make_grid(root, images_dir, out_dir, limit=0):
    grid = out_dir / "_comparison_grid"
    grid.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in EXT)
    if limit:
        imgs = imgs[:limit]
    print("grid images=%d -> %s" % (len(imgs), grid), flush=True)
    for i, f in enumerate(imgs):
        panels = []
        for name in PANELS:
            p = Path(images_dir) / f.name if name == "Original" else root / name / f.name
            panels.append((name, Image.open(p).convert("RGB") if p.exists() else None))
        valid = [im for _, im in panels if im is not None]
        if not valid:
            continue
        tw, th = valid[0].size
        tw2 = int(tw * PANEL_H / th)
        canvas = Image.new("RGB", (tw2 * len(panels), PANEL_H + LABEL_BAR), "white")
        draw = ImageDraw.Draw(canvas)
        for j, (name, im) in enumerate(panels):
            x0 = j * tw2
            if im is not None:
                canvas.paste(im.resize((tw2, PANEL_H)), (x0, LABEL_BAR))
            else:
                draw.rectangle([x0, LABEL_BAR, x0 + tw2 - 1, LABEL_BAR + PANEL_H - 1],
                               fill=(220, 220, 220))
            draw.text((x0 + 8, 8), name, fill=(0, 0, 0))
        canvas.save(grid / f.name, quality=92)
        if (i + 1) % 20 == 0:
            print("  %d/%d" % (i + 1, len(imgs)), flush=True)
    return grid


def gt_weed_area(label_dir, stem):
    p = label_dir / (stem + ".txt")
    if not p.exists():
        return 0.0
    import cv2
    import numpy as np
    m = np.zeros((640, 640), np.uint8)
    for line in p.read_text().splitlines():
        v = line.split()
        if len(v) < 7 or int(float(v[0])) != 1:
            continue
        pts = np.array(v[1:], dtype=np.float32)
        pts = pts[: (len(pts) // 2) * 2].reshape(-1, 2) * 640
        cv2.fillPoly(m, [pts.round().astype(np.int32)], 1)
    return float(m.sum())


def summarize(stats):
    by = {}
    for r in stats:
        by.setdefault(r["model"], []).append(r)
    out = []
    for m, rs in by.items():
        w = [r["weed_energy_ratio"] for r in rs if r.get("weed_energy_ratio") is not None]
        a = [r["active_anchors"] for r in rs]
        ws = sorted(w)
        out.append(dict(model=m, images=len(rs),
                        active_anchors_mean=round(st.mean(a), 2),
                        fallback=int(sum(1 for r in rs if r["fallback"])),
                        weed_n=len(w),
                        weed_energy_median=round(st.median(ws), 3) if ws else None,
                        weed_energy_mean=round(st.mean(w), 3) if w else None,
                        weed_energy_std=round(st.stdev(w), 3) if len(w) > 1 else None,
                        weed_gt1=round(sum(1 for x in w if x > 1) / len(w), 3) if w else None))
    order = {n: i for i, n in enumerate(PANELS)}
    return sorted(out, key=lambda r: order.get(r["model"], 99))


def html_img(p, max_w=2100):
    im = Image.open(p).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)))
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=78)
    return base64.b64encode(b.getvalue()).decode("ascii")


def report(summary, picks, out_dir, conf, variant="overall", pctl=90.0):
    rows = "".join(
        "<tr%s><td>%s</td><td>%d</td><td>%.2f</td><td>%d</td><td>%d</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
            ' class="ours"' if r["model"] == "DAFE-YOLO (Ours)" else "",
            r["model"], r["images"], r["active_anchors_mean"], r["fallback"],
            r["weed_n"],
            "%.3f" % r["weed_energy_median"] if r["weed_energy_median"] is not None else "—",
            "%.3f ± %.3f" % (r["weed_energy_mean"], r["weed_energy_std"])
            if r["weed_energy_mean"] is not None else "—",
            "%.1f%%" % (100 * r["weed_gt1"]) if r["weed_gt1"] is not None else "—")
        for r in summary)
    best = max((r for r in summary if r["weed_energy_median"] is not None),
               key=lambda r: r["weed_energy_median"], default=None)
    blocks = ""
    for p, why in picks:
        blocks += ('<figure><img src="data:image/jpeg;base64,%s">'
                   '<figcaption>%s <span class="why">%s</span></figcaption></figure>'
                   % (html_img(p), p.name, why))
    doc = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>LayerCAM 热力图对比 — 6 模型 × 89 张测试集</title>
<style>
body{font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif;margin:28px;color:#1f2328;background:#fff;max-width:1400px}
h1{font-size:21px;margin:0 0 6px}h2{font-size:16px;margin:26px 0 8px;padding-bottom:5px;border-bottom:2px solid #d0d7de}
.note{font-size:12.5px;color:#57606a;line-height:1.8;margin-bottom:18px;background:#f6f8fa;padding:12px 16px;border-left:3px solid #0969da}
table{border-collapse:collapse;font-size:13px;margin-bottom:8px}th,td{border:1px solid #d0d7de;padding:6px 12px;text-align:center}
th{background:#f6f8fa}td:first-child,th:first-child{text-align:left}tr.ours td{background:#f0f7ff}
figure{margin:18px 0}figure img{width:100%;border:1px solid #d0d7de}
figcaption{font-size:12px;color:#57606a;margin-top:5px}.why{color:#0969da}
code{background:#f6f8fa;padding:1px 5px;font-size:12px}
</style></head><body>
<h1>LayerCAM 热力图对比分析（对标 CEA2026 §3.5.3）</h1>
<div class="note">
方法：LayerCAM (Jiang et al., 2021, IEEE TIP)，<b>逐空间位置正梯度</b> w=ReLU(∂S/∂A<sub>ij</sub>) 加权特征图后沿通道求和，
区别于已有 Grad-CAM 链的全局平均梯度权重，保留细粒度定位信息。<br>
口径：目标层为分割头输入的多尺度特征 P3/P4/P5（stride 8/16/32），三尺度各自 LayerCAM → 归一化 → 等权平均 → 高斯平滑 → JET 叠加（alpha ∝ CAM）；
置信度阈值 <b>conf=@@CONF@@</b>（与论文一致），S 为满足阈值的 anchor <b>@@VARIANT@@</b> 类得分之和，不足 1 个时回退 top-100；
显示截断 <b>pctl=@@PCTL@@</b>（JET 归一化以 CAM 的该百分位为上限，越低则暖色/红色区越大、植株覆盖越完整，但背景着色也越多）。<br>
数据：固定 8:1:1 划分 test 集 89 张，全部出图；权重取各模型 seed=42 的 best.pt，与主对比表/实例着色口径一致；模型集为剔除 RTMDet 后的 6 模型版。<br>
框架差异：Ultralytics 8.x 侧输入 RGB/255、conf=max cls；YOLOv5n-seg 用官方 v7.0 链输入 BGR/255、conf=obj×cls，并单独 hook 其 Segment 头。其余渲染/得分/归一化口径一致。<br>
<b>weed_energy_ratio</b> = 平滑后原始 CAM 在 weed GT 掩码内的平均响应 / 全图平均响应（&gt;1 表示响应向杂草区域集中），仅对 weed 掩码 &gt;50 px 的图统计；active_anchors 是 conf 阈值下的高置信 anchor 数（NMS 前，非最终检测框数）。
</div>
<h2>定量汇总</h2>
<table><thead><tr><th>模型</th><th>出图数</th><th>active anchors 均值</th><th>回退次数</th><th>weed 统计图数</th><th>weed_energy 中位数</th><th>weed_energy mean±std</th><th>ratio&gt;1 占比</th></tr></thead>
<tbody>@@ROWS@@</tbody></table>
<p class="note">weed 响应集中度中位数最高：<b>@@BEST@@</b>。均值易被少数极端图拉高，故同时给出中位数与 ratio&gt;1 占比。该指标只反映特征响应的空间分布，不等同于 AP/F1 等精度指标，需与主表一起解读。</p>
<h2>代表性对比图（7 面板：原图 → v5 → v8 → 11 → 12 → 26 → Ours）</h2>
@@BLOCKS@@
<h2>全部结果</h2>
<div class="note">89 张 7 面板对比图：<code>visualization/layercam/_comparison_grid/</code>；
各模型单张热力图：<code>visualization/layercam/overall/&lt;模型名&gt;/</code>；
逐图统计：<code>visualization/layercam/overall/_stats_layercam_overall.json</code>；
本表数据：<code>visualization/layercam/layercam_stats_summary.csv</code>。</div>
</body></html>"""
    vlabel = {"overall": "最大", "maize": "maize(玉米幼株)", "weed": "weed(杂草)"}.get(variant, variant)
    for k, v in [("@@CONF@@", str(conf)), ("@@VARIANT@@", vlabel),
                 ("@@PCTL@@", "%g" % pctl), ("@@ROWS@@", rows),
                 ("@@BEST@@", best["model"] if best else "—"), ("@@BLOCKS@@", blocks)]:
        doc = doc.replace(k, v)
    p = out_dir / "layercam_report.html"
    p.write_text(doc, encoding="utf-8")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="visualization/layercam/overall")
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--stats-name", default="overall",
                    help="root 下统计文件名后缀，对应 _stats_layercam_<name>.json")
    ap.add_argument("--variant", default="overall", choices=["overall", "maize", "weed"])
    ap.add_argument("--pctl", type=float, default=90.0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    root, out_dir = Path(args.root), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = make_grid(root, args.images, out_dir, args.limit)
    stats = json.loads((root / ("_stats_layercam_%s.json" % args.stats_name)).read_text(encoding="utf-8"))
    summary = summarize(stats)
    with (out_dir / "layercam_stats_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    # 代表图：weed GT 面积最大的 2 张 + Ours 的 weed_energy_ratio 最高的 2 张
    label_dir = Path(args.labels) if args.labels else None
    by_ours = {r["image"]: (r.get("weed_energy_ratio") or 0)
               for r in stats if r["model"] == "DAFE-YOLO (Ours)"}
    areas = {p.name: gt_weed_area(label_dir, p.stem) for p in grid.iterdir()
             if p.suffix.lower() in EXT} if label_dir else {}
    picks, used = [], set()
    for key, why in [(sorted(areas, key=areas.get, reverse=True), "weed GT 面积最大"),
                     (sorted(by_ours, key=by_ours.get, reverse=True), "Ours 的 weed 响应集中度最高")]:
        for name in list(key)[:2]:
            p = grid / name
            if p.exists() and name not in used:
                picks.append((p, why))
                used.add(name)
    print("picks:", [(p.name, w) for p, w in picks], flush=True)
    print("REPORT", report(summary, picks, out_dir, args.conf, args.variant, args.pctl), flush=True)
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
