# -*- coding: utf-8 -*-
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

IMGSZ = 640
TOPK = 100
ALPHA = 0.6
BLUR_SIGMA = 3.0
PCTL = 90.0

YOLO_MODELS = [
    ("Ours", "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt"),
    ("YOLO26n-seg", "runs/maize811/baseline_811_s42/weights/best.pt"),
    ("YOLO11n-seg", "runs/contrast811/yolo11n-seg_811_s42/weights/best.pt"),
    ("YOLOv8n-seg", "runs/contrast811/yolov8n-seg_811_s42/weights/best.pt"),
]


def multiscale_cam(feats, grads, size=IMGSZ):
    cams = []
    for a, g in zip(feats, grads):
        if a is None or g is None:
            continue
        w = g.mean(dim=(2, 3), keepdim=True)              # (1,C,1,1)
        cam = torch.relu((w * a).sum(dim=1))[0]            # (h,w)
        cam = cv2.resize(cam.detach().float().cpu().numpy(), (size, size),
                         interpolation=cv2.INTER_LINEAR)
        lo, hi = float(cam.min()), float(cam.max())
        cam = (cam - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(cam)
        cams.append(cam)
    return np.mean(cams, axis=0) if cams else None


def score_from_cls(cls, variant, topk=TOPK):
    if variant == "overall":
        s = cls.max(dim=1).values[0]                       # (N,)
    else:
        ci = 0 if variant == "maize" else 1
        s = cls[0, ci]
    k = min(topk, s.numel())
    return s.topk(k).values.sum()


def overlay(img_bgr, cam, alpha=ALPHA, sigma=BLUR_SIGMA, pctl=PCTL):
    cam = cv2.GaussianBlur(cam.astype(np.float32), (0, 0), sigma)
    cam_metric = cam
    ref = max(float(np.percentile(cam, pctl)), 1e-8)
    cam_n = np.clip(cam / ref, 0, 1)
    heat = cv2.applyColorMap(np.uint8(cam_n * 255), cv2.COLORMAP_JET)
    a = (alpha * cam_n)[..., None]
    out = img_bgr.astype(np.float32) * (1 - a) + heat.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8), cam_metric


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


# ---------------------------------------------------------------- YOLO
def run_yolo(args, imgs, out_dir):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ultralytics import YOLO

    stats = []
    for name, wrel in YOLO_MODELS:
        wpath = Path(wrel)
        if not wpath.exists():
            print(f"[skip] {name}: {wpath}")
            continue
        net = YOLO(str(wpath)).model.float().eval().to("cuda:0")
        for p_ in net.parameters():
            p_.requires_grad_(True)
        head = net.model[-1]
        nc = int(getattr(head, "nc", 2))
        cache = {}

        def pre_hook(_m, inp):
            xs = inp[0]
            cache["x"] = list(xs)
            for t in cache["x"]:
                if torch.is_tensor(t) and t.requires_grad:
                    t.retain_grad()

        h = head.register_forward_pre_hook(pre_hook)
        sub = out_dir / name
        sub.mkdir(parents=True, exist_ok=True)
        print(f"\n===== {name} (nc={nc}) =====", flush=True)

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

            feats = cache["x"]
            grads = [t.grad for t in feats]
            cam = multiscale_cam(feats, grads)
            cache.clear()
            if cam is None:
                print(f"  [warn] {p.name}: CAM 为空")
                continue

            vis, cam_n = overlay(img, cam, pctl=args.pctl)
            cv2.imwrite(str(sub / p.name), vis)

            gm = gt_weed_mask(Path(args.labels) / (p.stem + ".txt"))
            if gm.sum() > 50:
                ratio = float(cam_n[gm > 0].mean() / max(cam_n.mean(), 1e-8))
                stats.append(dict(model=name, image=p.name, weed_energy_ratio=ratio))

            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(imgs)}", flush=True)
        h.remove()
        del net
        torch.cuda.empty_cache()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="overall", choices=["overall", "weed", "maize"])
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pctl", type=float, default=PCTL,
                    help="归一化分位数：越低红区越大（默认 90）")
    args = ap.parse_args()

    imgs = list_images(args.images)
    if args.limit:
        imgs = imgs[: args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"variant={args.variant}  images={len(imgs)}  out={out_dir}", flush=True)

    stats = run_yolo(args, imgs, out_dir)

    if stats:
        jf = out_dir / f"_stats_{args.variant}.json"
        jf.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print("STATS", jf)
    print("CAM_DONE", out_dir)


if __name__ == "__main__":
    main()
