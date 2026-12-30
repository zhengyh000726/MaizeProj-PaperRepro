# -*- coding: utf-8 -*-
"""LayerCAM 覆盖率扫描：量化「红区覆盖植株的完全程度」与「背景误覆盖」的权衡。

复用 rtmdet_deploy/layercam_heatmap.py 的模型加载、得分与 LayerCAM 核心，
一次前向得到 CAM，再对多个 (variant, conf, pctl) 组合评估渲染后覆盖率。

指标（在 640×640 上，GT 由 YOLO-seg 多边形标签还原）：
  cover_maize@T : maize GT 内被 cam_n>=T 覆盖的像素比例（越接近 1 越"覆盖完全"）
  cover_weed@T  : weed GT 内被 cam_n>=T 覆盖的像素比例
  bg_leak@T     : cam_n>=T 的像素中落在两类 GT 之外的比例（越低越干净）
  warm_frac@T   : cam_n>=T 占全图比例
  gt_energy     : 原始 CAM 能量中落在两类 GT 内的比例
T 取 0.5（暖色显著区）与 0.8（JET 红区）两档。

用法:
  cd ~/MaizeProj
  CUDA_VISIBLE_DEVICES=4 python rtmdet_deploy/layercam_coverage.py \
      --images datasets/maize/test/images --labels datasets/maize/test/labels \
      --variants overall,maize --confs 0.5,0.25,0.1 --pctls 90,75,60,50 \
      --limit 12 --out /tmp/layercam_scan
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layercam_heatmap as L

THRESHOLDS = (0.5, 0.8)


def gt_masks(label_path, size=L.IMGSZ):
    """返回 (maize, weed, both) uint8 掩码；class 0=maize, 1=weed。"""
    a = np.zeros((size, size), np.uint8)
    b = np.zeros((size, size), np.uint8)
    if not label_path.exists():
        return a, b, a | b
    for line in label_path.read_text().splitlines():
        v = line.split()
        if len(v) < 7:
            continue
        c = int(float(v[0]))
        if c not in (0, 1):
            continue
        pts = np.array(v[1:], dtype=np.float32)
        pts = pts[: (len(pts) // 2) * 2].reshape(-1, 2) * size
        cv2.fillPoly(a if c == 0 else b, [pts.round().astype(np.int32)], 1)
    return a, b, a | b


def measure(cam, gts, pctl, sigma=L.BLUR_SIGMA):
    """返回该 pctl 下的一组覆盖率指标；cam 为三尺度融合后的原始 CAM。"""
    c = cv2.GaussianBlur(cam.astype(np.float32), (0, 0), sigma)
    ref = max(float(np.percentile(c, pctl)), 1e-8)
    n = np.clip(c / ref, 0, 1)
    mz, wd, both = gts
    tot = max(c.sum(), 1e-8)
    d = {}
    for t in THRESHOLDS:
        hi = n >= t
        k = "@%.1f" % t
        d["cover_maize" + k] = float(hi[mz > 0].mean()) if mz.sum() > 50 else None
        d["cover_weed" + k] = float(hi[wd > 0].mean()) if wd.sum() > 50 else None
        d["bg_leak" + k] = float(hi[both == 0].sum() / max(hi.sum(), 1))
        d["warm_frac" + k] = float(hi.mean())
    d["gt_energy"] = float(c[both > 0].sum() / tot) if both.sum() > 0 else None
    d["weed_energy_ratio"] = (float(c[wd > 0].mean() / max(c.mean(), 1e-8))
                              if wd.sum() > 50 else None)
    return d


def render(cam, img_bgr, pctl, alpha=L.ALPHA, sigma=L.BLUR_SIGMA):
    c = cv2.GaussianBlur(cam.astype(np.float32), (0, 0), sigma)
    ref = max(float(np.percentile(c, pctl)), 1e-8)
    n = np.clip(c / ref, 0, 1)
    heat = cv2.applyColorMap(np.uint8(n * 255), cv2.COLORMAP_JET)
    a = (alpha * n)[..., None]
    return np.clip(img_bgr.astype(np.float32) * (1 - a) +
                   heat.astype(np.float32) * a, 0, 255).astype(np.uint8)


def score_vec(net_out, framework, nc, variant):
    if framework == "ultra":
        y = net_out[0][0] if isinstance(net_out[0], tuple) else net_out[0]
        cls = y[:, 4:4 + nc, :]
        if variant == "overall":
            return cls.max(dim=1).values[0]
        return cls[0, 0 if variant == "maize" else 1]
    pred = net_out[0]
    if isinstance(pred, (list, tuple)):
        pred = pred[0]
    if pred.dim() == 3:
        pred = pred[0]
    obj, c = pred[:, 4], pred[:, 5:5 + nc]
    if variant == "overall":
        return obj * c.max(dim=1).values
    return obj * c[:, 0 if variant == "maize" else 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="overall,maize")
    ap.add_argument("--confs", default="0.5,0.25,0.1")
    ap.add_argument("--pctls", default="90,75,60,50")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--suite", default="all", choices=["all", "ultra", "v5"])
    ap.add_argument("--render", default="",
                    help="形如 'maize:0.5:60'，额外把该组合的叠加图写到 --out/render/")
    args = ap.parse_args()

    variants = args.variants.split(",")
    confs = [float(x) for x in args.confs.split(",")]
    pctls = [float(x) for x in args.pctls.split(",")]
    imgs = L.list_images(args.images)
    if args.limit:
        imgs = imgs[: args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    label_dir = Path(args.labels)
    gts = {p.name: gt_masks(label_dir / (p.stem + ".txt")) for p in imgs}

    rnd = None
    if args.render:
        rv, rc, rp = args.render.split(":")
        rnd = (rv, float(rc), float(rp))
        (out_dir / "render").mkdir(exist_ok=True)

    records = []
    render_stats = []
    models = []
    if args.suite in ("all", "ultra"):
        models += [("ultra", n, w) for n, w in L.ULTRA_MODELS if w is not None]
    if args.suite in ("all", "v5"):
        models.append(("v5", "YOLOv5n-seg", L.V5_WEIGHT))

    for framework, name, wrel in models:
        print("\n===== %s (%s) =====" % (name, framework), flush=True)
        cache = {}

        def pre_hook(_m, inp):
            cache["x"] = list(inp[0])
            for t in cache["x"]:
                if torch.is_tensor(t) and t.requires_grad:
                    t.retain_grad()

        if framework == "ultra":
            sys.path.insert(0, str(L.ROOT))
            from ultralytics import YOLO
            net = YOLO(str(L.ROOT / wrel)).model.float().eval().to("cuda:0")
            for p_ in net.parameters():
                p_.requires_grad_(True)
            head = net.model[-1]
            nc = int(getattr(head, "nc", 2))
            h = head.register_forward_pre_hook(pre_hook)
            stride = None
        else:
            v5 = L.ROOT / "yolov5_v7"
            sys.path.insert(0, str(v5))
            sys.path.insert(0, str(v5 / "deps"))
            from models.common import DetectMultiBackend
            net = DetectMultiBackend(str(L.ROOT / wrel),
                                     device=torch.device("cuda:0"), data=None, fp16=False)
            inner = net.model
            inner = inner.model if hasattr(inner, "model") else inner
            head = inner[-1]
            for p_ in inner.parameters():
                p_.requires_grad_(True)
            nc = int(head.nc)
            h = head.register_forward_pre_hook(pre_hook)
            stride = int(net.stride)

        for i, p in enumerate(imgs):
            img = cv2.imread(str(p))
            x, _ = L.make_tensor(img, framework, stride=stride)
            for variant in variants:
                for conf in confs:
                    net.zero_grad(set_to_none=True)
                    if framework == "ultra":
                        outs = net(x)
                    else:
                        outs = net(x, augment=False)
                    s = score_vec(outs, framework, nc, variant)
                    score, n_active, fb = L.score_from_vec(s, conf)
                    score.backward()
                    feats, grads = cache["x"], [t.grad for t in cache["x"]]
                    cache.clear()
                    cam = L.multiscale_layercam(feats, grads)
                    if cam is None:
                        continue
                    for pctl in pctls:
                        m = measure(cam, gts[p.name], pctl)
                        records.append(dict(model=name, image=p.name,
                                            variant=variant, conf=conf, pctl=pctl,
                                            active_anchors=n_active, fallback=fb, **m))
                        if rnd and rnd[0] == variant and rnd[1] == conf and pctl == rnd[2]:
                            sub = out_dir / "render" / name
                            sub.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(sub / p.name), render(cam, img, rnd[2]))
                            rec = dict(model=name, image=p.name,
                                       active_anchors=n_active,
                                       fallback=fb)
                            if m["weed_energy_ratio"] is not None:
                                rec["weed_energy_ratio"] = m["weed_energy_ratio"]
                            render_stats.append(rec)
            if (i + 1) % 10 == 0:
                print("  %d/%d" % (i + 1, len(imgs)), flush=True)
        h.remove()
        del net
        torch.cuda.empty_cache()

    jp = out_dir / "coverage_records.json"
    jp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    if rnd:
        (out_dir / "render" / ("_stats_layercam_%s.json" % rnd[0])).write_text(
            json.dumps(render_stats, ensure_ascii=False, indent=1),
            encoding="utf-8")
        print("RENDER_STATS", out_dir / "render" / ("_stats_layercam_%s.json" % rnd[0]),
              len(render_stats), flush=True)
    # 按 (variant, conf, pctl, model) 汇总
    groups = {}
    for r in records:
        groups.setdefault((r["variant"], r["conf"], r["pctl"], r["model"]), []).append(r)
    keys = ["cover_maize@0.5", "cover_weed@0.5", "bg_leak@0.5", "warm_frac@0.5",
            "cover_maize@0.8", "bg_leak@0.8", "gt_energy", "active_anchors"]
    rows = []
    for (v, c, pc, m), rs in sorted(groups.items()):
        row = dict(variant=v, conf=c, pctl=pc, model=m, n=len(rs))
        for k in keys:
            vals = [r[k] for r in rs if r.get(k) is not None]
            row[k] = round(float(np.mean(vals)), 4) if vals else None
        rows.append(row)
    cp = out_dir / "coverage_scan.csv"
    with cp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("SCAN_DONE records=%d groups=%d -> %s / %s" %
          (len(records), len(rows), cp, jp), flush=True)


if __name__ == "__main__":
    main()
