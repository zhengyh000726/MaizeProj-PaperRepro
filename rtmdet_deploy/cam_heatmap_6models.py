# -*- coding: utf-8 -*-
"""
6-model Grad-CAM heat maps on the test set (pctl=90 and pctl=85 in one pass).

Derived from rtmdet_deploy/cam_heatmap.py (the original 90%/85% chain).
Changes:
  - RTMDet-Ins-Tiny removed.
  - YOLOv5n-seg (official v7.0 chain) and YOLOv12n-seg added.
  - A single forward/backward pass renders both pctl=90 and pctl=85,
    since pctl only changes the display normalisation and not the CAM itself.

Everything else is kept identical to the original chain:
  target layers = head inputs (P3/P4/P5, stride 8/16/32)
  score S       = sum of the top-100 anchor class scores
                  (overall: max class score; maize/weed: that class only)
  CAM           = per-scale GAP-weighted Grad-CAM, normalised, averaged
  overlay       = JET, alpha = 0.6 * cam, Gaussian sigma = 3.0
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path("/home/zhengyuhan/MaizeProj")
sys.path.insert(0, str(ROOT))

IMGSZ = 640
TOPK = 100
ALPHA = 0.6
BLUR_SIGMA = 3.0
PCTLS = (90.0, 85.0)

# Original cam/ naming is kept for the four existing models.
ULTRA_MODELS = [
    ("Ours", "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt"),
    ("YOLO26n-seg", "runs/maize811/baseline_811_s42/weights/best.pt"),
    ("YOLO11n-seg", "runs/contrast811/yolo11n-seg_811_s42/weights/best.pt"),
    ("YOLOv8n-seg", "runs/contrast811/yolov8n-seg_811_s42/weights/best.pt"),
    ("YOLOv12n-seg", "runs/contrast811/yolo12n-seg_811_s42/weights/best.pt"),
]
V5_NAME = "YOLOv5n-seg"
V5_WEIGHT = ROOT / "yolov5_v7/runs/maize811/v5n-seg_811_s423/weights/best.pt"


# --------------------------------------------------------------- CAM core
def multiscale_cam(feats, grads, size=IMGSZ):
    cams = []
    for a, g in zip(feats, grads):
        if a is None or g is None:
            continue
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * a).sum(dim=1))[0]
        cam = cv2.resize(cam.detach().float().cpu().numpy(), (size, size),
                         interpolation=cv2.INTER_LINEAR)
        lo, hi = float(cam.min()), float(cam.max())
        cam = (cam - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(cam)
        cams.append(cam)
    return np.mean(cams, axis=0) if cams else None


def score_from_cls(cls, variant, topk=TOPK):
    """cls: (1, nc, N); returns the scalar score for backward."""
    if variant == "overall":
        s = cls.max(dim=1).values[0]
    else:
        s = cls[0, 0 if variant == "maize" else 1]
    return s.topk(min(topk, s.numel())).values.sum()


def score_from_vec(s, topk=TOPK):
    """v5 v7.0: s = obj * cls, same top-k sum as the 8.x chain."""
    return s.topk(min(topk, s.numel())).values.sum()


def overlay_both(img_bgr, cam, pctls=PCTLS):
    cam = cv2.GaussianBlur(cam.astype(np.float32), (0, 0), BLUR_SIGMA)
    cam_metric = cam
    outs = {}
    for pctl in pctls:
        ref = max(float(np.percentile(cam, pctl)), 1e-8)
        cam_n = np.clip(cam / ref, 0, 1)
        heat = cv2.applyColorMap(np.uint8(cam_n * 255), cv2.COLORMAP_JET)
        a = (ALPHA * cam_n)[..., None]
        out = img_bgr.astype(np.float32) * (1 - a) + heat.astype(np.float32) * a
        outs[pctl] = np.clip(out, 0, 255).astype(np.uint8)
    return outs, cam_metric


def gt_weed_mask(label_path, size=IMGSZ):
    m = np.zeros((size, size), np.uint8)
    if not label_path.exists():
        return m
    for line in label_path.read_text().splitlines():
        v = line.split()
        if len(v) < 7 or int(float(v[0])) != 1:
            continue
        pts = np.array(v[1:], dtype=np.float32)
        pts = pts[: (len(pts) // 2) * 2].reshape(-1, 2)
        pts[:, 0] *= size
        pts[:, 1] *= size
        cv2.fillPoly(m, [pts.round().astype(np.int32)], 1)
    return m


def list_images(d):
    return sorted(p for p in Path(d).iterdir()
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})


def log_vis(args, name, p, outs, cam_metric):
    for pctl, vis in outs.items():
        sub = (args.out90 if pctl == 90.0 else args.out85) / args.variant / name
        sub.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sub / p.name), vis)
    gm = gt_weed_mask(Path(args.labels) / (p.stem + ".txt"))
    rec = dict(model=name, image=p.name)
    if gm.sum() > 50:
        rec["weed_energy_ratio"] = float(cam_metric[gm > 0].mean() /
                                         max(cam_metric.mean(), 1e-8))
    return rec


# --------------------------------------------------------- Ultralytics 8.x
def run_ultra(args, imgs):
    from ultralytics import YOLO

    stats = []
    for name, wrel in ULTRA_MODELS:
        wpath = ROOT / wrel
        if not wpath.exists():
            print("[skip] %s: %s" % (name, wpath), flush=True)
            continue
        net = YOLO(str(wpath)).model.float().eval().to("cuda:0")
        for p_ in net.parameters():
            p_.requires_grad_(True)
        head = net.model[-1]
        nc = int(getattr(head, "nc", 2))
        cache = {}

        def pre_hook(_m, inp):
            cache["x"] = list(inp[0])
            for t in cache["x"]:
                if torch.is_tensor(t) and t.requires_grad:
                    t.retain_grad()

        h = head.register_forward_pre_hook(pre_hook)
        print("\n===== %s (nc=%d, ultra) =====" % (name, nc), flush=True)
        for i, p in enumerate(imgs):
            img = cv2.imread(str(p))
            x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).float()
            x = (x.permute(2, 0, 1)[None] / 255.0).to("cuda:0")
            net.zero_grad(set_to_none=True)
            outs = net(x)
            y = outs[0][0] if isinstance(outs[0], tuple) else outs[0]
            cls = y[:, 4:4 + nc, :]
            s = score_from_cls(cls, args.variant)
            s.backward()
            feats, grads = cache["x"], [t.grad for t in cache["x"]]
            cache.clear()
            cam = multiscale_cam(feats, grads)
            if cam is None:
                print("  [warn] %s CAM empty" % p.name, flush=True)
                continue
            vis, cam_metric = overlay_both(img, cam)
            stats.append(log_vis(args, name, p, vis, cam_metric))
            if (i + 1) % 20 == 0:
                print("  %d/%d" % (i + 1, len(imgs)), flush=True)
        h.remove()
        del net
        torch.cuda.empty_cache()
    return stats


# ---------------------------------------------------------- YOLOv5 v7.0
def run_v5(args, imgs):
    v5 = ROOT / "yolov5_v7"
    sys.path.insert(0, str(v5))
    sys.path.insert(0, str(v5 / "deps"))
    from models.common import DetectMultiBackend
    from utils.augmentations import letterbox

    if not V5_WEIGHT.exists():
        print("[skip] %s: %s" % (V5_NAME, V5_WEIGHT), flush=True)
        return []
    model = DetectMultiBackend(str(V5_WEIGHT), device=torch.device("cuda:0"),
                               data=None, fp16=False)
    inner = model.model
    inner = inner.model if hasattr(inner, "model") else inner
    head = inner[-1]
    for p_ in inner.parameters():
        p_.requires_grad_(True)
    nc = int(head.nc)
    stride = int(model.stride)
    cache = {}

    def pre_hook(_m, inp):
        cache["x"] = list(inp[0])
        for t in cache["x"]:
            if torch.is_tensor(t) and t.requires_grad:
                t.retain_grad()

    h = head.register_forward_pre_hook(pre_hook)
    print("\n===== %s (nc=%d, v5 v7.0) =====" % (V5_NAME, nc), flush=True)
    stats = []
    for i, p in enumerate(imgs):
        img = cv2.imread(str(p))
        im = letterbox(img, IMGSZ, stride=stride, auto=False)[0]
        x = torch.from_numpy(np.ascontiguousarray(im.transpose((2, 0, 1))[::-1]))
        x = x.to("cuda:0").float().div(255.0)[None]
        model.zero_grad(set_to_none=True)
        out = model(x, augment=False)
        pred = out[0]
        if isinstance(pred, (list, tuple)):
            pred = pred[0]
        if pred.dim() == 3:
            pred = pred[0]
        obj = pred[:, 4]
        c = pred[:, 5:5 + nc]
        if args.variant == "overall":
            s = obj * c.max(dim=1).values
        else:
            s = obj * c[:, 0 if args.variant == "maize" else 1]
        score_from_vec(s).backward()
        feats, grads = cache["x"], [t.grad for t in cache["x"]]
        cache.clear()
        cam = multiscale_cam(feats, grads)
        if cam is None:
            print("  [warn] %s CAM empty" % p.name, flush=True)
            continue
        vis, cam_metric = overlay_both(img, cam)
        stats.append(log_vis(args, V5_NAME, p, vis, cam_metric))
        if (i + 1) % 20 == 0:
            print("  %d/%d" % (i + 1, len(imgs)), flush=True)
    h.remove()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["ultra", "v5"])
    ap.add_argument("--variant", required=True, choices=["overall", "weed", "maize"])
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out90", required=True)
    ap.add_argument("--out85", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.out90 = Path(args.out90)
    args.out85 = Path(args.out85)

    imgs = list_images(args.images)
    if args.limit:
        imgs = imgs[: args.limit]
    print("GradCAM6 suite=%s variant=%s pctl=90,85 images=%d" %
          (args.suite, args.variant, len(imgs)), flush=True)
    stats = run_ultra(args, imgs) if args.suite == "ultra" else run_v5(args, imgs)
    tag = "yolo" if args.suite == "ultra" else "v5"
    jf = args.out90 / args.variant / ("_stats_%s_%s.json" % (tag, args.variant))
    jf.parent.mkdir(parents=True, exist_ok=True)
    jf.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("STATS", jf, flush=True)
    print("CAM6_DONE", args.suite, args.variant, flush=True)


if __name__ == "__main__":
    main()
