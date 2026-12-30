# -*- coding: utf-8 -*-
"""LayerCAM (Jiang et al., 2021, IEEE TIP) 热力图 —— 6 模型统一口径。

对应参考论文 CEA2026 (Computers and Electronics in Agriculture 255, 112363)
3.5.3 "LayerCAM heat map comparative analysis"：confidence threshold 0.5，
用色彩强度表示不同空间位置的特征贡献，比较各模型对目标区域的响应集中度。

与项目已有 Grad-CAM 链 (rtmdet_deploy/cam_heatmap.py) 的唯一本质区别：
    Grad-CAM   : w_k = GAP(dS/dA_k)                 -> 每通道一个标量
    LayerCAM   : w_ij^k = ReLU(dS/dA_k[i,j])       -> 逐空间位置一个权重
    CAM        = ReLU( sum_k w^k (.) A^k )
LayerCAM 不做空间平均，保留细粒度定位信息，更适合密集/细长目标的实例分割。

其余口径与 cam_heatmap.py 完全一致（保证可与旧图对照）：
  目标层 = 送入分割头的多尺度特征 P3/P4/P5 (stride 8/16/32, 80/40/20)
  得分 S = 每 anchor 最大类得分 (>= conf 0.5 的 anchor 之和；不足则回退 top-100)
  融合   = 三尺度各自 LayerCAM -> 归一化 [0,1] -> 等权平均 -> 高斯平滑
  叠色   = JET，alpha = 0.6 * cam_n，低响应区域保留原图

框架差异（唯一不完全同构处，已在报告注明）：
  Ultralytics 8.x 模型输入 RGB/255，cls 头已 sigmoid，conf = max cls；
  YOLOv5 v7.0 官方链输入 BGR/255，conf = obj * cls，需单独 hook 其 Segment 头。

用法:
  cd ~/MaizeProj
  CUDA_VISIBLE_DEVICES=4 python rtmdet_deploy/layercam_heatmap.py \
      --images datasets/maize/test/images --labels datasets/maize/test/labels \
      --out visualization/layercam/overall --conf 0.5
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
IMGSZ = 640
TOPK = 100
ALPHA = 0.6
BLUR_SIGMA = 3.0
PCTL = 90.0

# 6 模型 = 剔除 RTMDet 后的主对比表口径；s42 权重，与主表/可视化一致
ULTRA_MODELS = [
    ("YOLOv5n-seg", None),  # v7.0 官方链，单独处理
    ("YOLOv8n-seg", "runs/contrast811/yolov8n-seg_811_s42/weights/best.pt"),
    ("YOLO11n-seg", "runs/contrast811/yolo11n-seg_811_s42/weights/best.pt"),
    ("YOLOv12n-seg", "runs/contrast811/yolo12n-seg_811_s42/weights/best.pt"),
    ("YOLO26n-seg", "runs/maize811/baseline_811_s42/weights/best.pt"),
    ("DAFE-YOLO (Ours)", "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt"),
]
V5_WEIGHT = "yolov5_v7/runs/maize811/v5n-seg_811_s423/weights/best.pt"


# ------------------------------------------------------------- LayerCAM 核心
def multiscale_layercam(feats, grads, size=IMGSZ):
    """feats/grads: 同层级的 [(1,C,h,w)]；逐像素正梯度加权后沿通道求和。"""
    cams = []
    for a, g in zip(feats, grads):
        if a is None or g is None:
            continue
        w = torch.relu(g)                                # (1,C,h,w) 逐位置权重
        cam = torch.relu((w * a).sum(dim=1))[0]          # (h,w)
        cam = cv2.resize(cam.detach().float().cpu().numpy(), (size, size),
                         interpolation=cv2.INTER_LINEAR)
        lo, hi = float(cam.min()), float(cam.max())
        cam = (cam - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(cam)
        cams.append(cam)
    return np.mean(cams, axis=0) if cams else None


def score_from_vec(s, conf, topk=TOPK):
    """s: (N,) 每 anchor 的类得分；返回 (标量 score, 参与反传的 anchor 数, 回退标志)。"""
    sel = s >= conf
    n = int(sel.sum())
    if n >= 1:
        return s[sel].sum(), n, False
    k = min(topk, s.numel())
    return s.topk(k).values.sum(), k, True


def overlay(img_bgr, cam, alpha=ALPHA, sigma=BLUR_SIGMA, pctl=PCTL):
    cam = cv2.GaussianBlur(cam.astype(np.float32), (0, 0), sigma)
    cam_metric = cam                                    # 定量指标用截断前原始 CAM
    ref = max(float(np.percentile(cam, pctl)), 1e-8)
    cam_n = np.clip(cam / ref, 0, 1)
    heat = cv2.applyColorMap(np.uint8(cam_n * 255), cv2.COLORMAP_JET)
    a = (alpha * cam_n)[..., None]
    out = img_bgr.astype(np.float32) * (1 - a) + heat.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8), cam_metric


def gt_weed_mask(label_path, size=IMGSZ):
    """YOLO-seg 多边形标签 -> weed(class 1) 的 GT 掩码。"""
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


def make_tensor(img, framework, stride=None):
    """按各框架原生输入口径构造 (1,3,640,640) 张量；返回 (x, 显示用原图)。"""
    if framework == "ultra":
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).float()
        return (x.permute(2, 0, 1)[None] / 255.0).to("cuda:0"), img
    from utils.augmentations import letterbox
    im = letterbox(img, IMGSZ, stride=stride, auto=False)[0]
    x = torch.from_numpy(np.ascontiguousarray(im.transpose((2, 0, 1))[::-1]))
    return x.to("cuda:0").float().div(255.0)[None], img


def save_stats(out_dir, stats, name):
    p = out_dir / name
    p.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("STATS", p, flush=True)


def log_vis(out_dir, name, p, vis, cam_metric, label_dir, n_active, fallback):
    sub = out_dir / name
    sub.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sub / p.name), vis)
    rec = dict(model=name, image=p.name, active_anchors=n_active, fallback=fallback)
    gm = gt_weed_mask(label_dir / (p.stem + ".txt")) if label_dir else None
    if gm is not None and gm.sum() > 50:
        rec["weed_energy_ratio"] = float(cam_metric[gm > 0].mean() /
                                         max(cam_metric.mean(), 1e-8))
    return rec


# ------------------------------------------------------------- Ultralytics 8.x
def run_ultra(args, imgs, out_dir, label_dir, only=None):
    sys.path.insert(0, str(ROOT))
    from ultralytics import YOLO

    stats = []
    for name, wrel in ULTRA_MODELS:
        if wrel is None:
            continue
        if only and name != only:
            continue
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
            x, _ = make_tensor(img, "ultra")
            net.zero_grad(set_to_none=True)
            outs = net(x)
            y = outs[0][0] if isinstance(outs[0], tuple) else outs[0]   # (1,4+nc+nm,N)
            cls = y[:, 4:4 + nc, :]                                      # 已 sigmoid
            if args.variant == "overall":
                s = cls.max(dim=1).values[0]
            else:
                s = cls[0, 0 if args.variant == "maize" else 1]
            score, n_active, fallback = score_from_vec(s, args.conf)
            score.backward()
            feats, grads = cache["x"], [t.grad for t in cache["x"]]
            cache.clear()
            cam = multiscale_layercam(feats, grads)
            if cam is None:
                print("  [warn] %s: CAM 为空" % p.name, flush=True)
                continue
            vis, cam_metric = overlay(img, cam, pctl=args.pctl)
            stats.append(log_vis(out_dir, name, p, vis, cam_metric,
                                 label_dir, n_active, fallback))
            if (i + 1) % 20 == 0:
                print("  %d/%d" % (i + 1, len(imgs)), flush=True)
        h.remove()
        del net
        torch.cuda.empty_cache()
    return stats


# ------------------------------------------------------------- YOLOv5 v7.0
def run_v5(args, imgs, out_dir, label_dir):
    v5 = ROOT / "yolov5_v7"
    sys.path.insert(0, str(v5))
    sys.path.insert(0, str(v5 / "deps"))
    from models.common import DetectMultiBackend

    name = "YOLOv5n-seg"
    wpath = ROOT / V5_WEIGHT
    if not wpath.exists():
        print("[skip] %s: %s" % (name, wpath), flush=True)
        return []
    model = DetectMultiBackend(str(wpath), device=torch.device("cuda:0"),
                               data=None, fp16=False)
    inner = model.model
    inner = inner.model if hasattr(inner, "model") else inner
    head = inner[-1]
    for p_ in inner.parameters():
        p_.requires_grad_(True)
    nc = int(head.nc)
    cache = {}

    def pre_hook(_m, inp):
        cache["x"] = list(inp[0])
        for t in cache["x"]:
            if torch.is_tensor(t) and t.requires_grad:
                t.retain_grad()

    h = head.register_forward_pre_hook(pre_hook)
    stride = int(model.stride)
    print("\n===== %s (nc=%d, v5 v7.0) =====" % (name, nc), flush=True)
    stats = []
    for i, p in enumerate(imgs):
        img = cv2.imread(str(p))
        x, _ = make_tensor(img, "v5", stride=stride)
        model.zero_grad(set_to_none=True)
        out = model(x, augment=False)                  # (pred(1,N,no), proto, feats)
        pred = out[0]
        if isinstance(pred, (list, tuple)):
            pred = pred[0]
        if pred.dim() == 3:                           # (1,N,no) -> (N,no)
            pred = pred[0]
        obj = pred[:, 4]                              # (N,)
        c = pred[:, 5:5 + nc]                         # (N,nc) 已 sigmoid
        if args.variant == "overall":
            s = obj * c.max(dim=1).values
        else:
            s = obj * c[:, 0 if args.variant == "maize" else 1]
        score, n_active, fallback = score_from_vec(s, args.conf)
        score.backward()
        feats, grads = cache["x"], [t.grad for t in cache["x"]]
        cache.clear()
        cam = multiscale_layercam(feats, grads)
        if cam is None:
            print("  [warn] %s: CAM 为空" % p.name, flush=True)
            continue
        vis, cam_metric = overlay(img, cam, pctl=args.pctl)
        stats.append(log_vis(out_dir, name, p, vis, cam_metric,
                             label_dir, n_active, fallback))
        if (i + 1) % 20 == 0:
            print("  %d/%d" % (i + 1, len(imgs)), flush=True)
    h.remove()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["all", "ultra", "v5"])
    ap.add_argument("--variant", default="overall", choices=["overall", "weed", "maize"])
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.5,
                    help="参与反传的 anchor 置信度阈值（论文 3.5.3 用 0.5）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pctl", type=float, default=PCTL)
    args = ap.parse_args()

    imgs = list_images(args.images)
    if args.limit:
        imgs = imgs[: args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    label_dir = Path(args.labels) if args.labels else None
    print("LayerCAM variant=%s conf=%s images=%d out=%s" %
          (args.variant, args.conf, len(imgs), out_dir), flush=True)

    stats = []
    if args.suite in ("all", "ultra"):
        stats += run_ultra(args, imgs, out_dir, label_dir)
    if args.suite in ("all", "v5"):
        stats += run_v5(args, imgs, out_dir, label_dir)
    save_stats(out_dir, stats, "_stats_layercam_%s.json" % args.variant)
    print("LAYERCAM_DONE", out_dir, flush=True)


if __name__ == "__main__":
    main()
