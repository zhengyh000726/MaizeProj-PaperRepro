# -*- coding: utf-8 -*-
"""
测试集热力图（Grad-CAM）—— 五模型统一口径
=========================================
口径定义（跨框架一致，避免"各画各的"）：
  目标层 = 送入检测头/分割头的多尺度特征（stride 8/16/32，即 80×80 / 40×40 / 20×20）
  得分 S = 置信度最高的前 k 个 anchor（默认 k=100）的类别得分之和
           variant=overall 取每 anchor 的最大类得分；variant=weed/maize 只取该类
  融合   = 每个尺度各自算 Grad-CAM -> 归一化到 [0,1] -> 三尺度等权平均 -> 高斯平滑
  叠色   = JET，透明度与 CAM 值成正比（alpha = 0.6 * cam），低注意力区域保留原图

为什么用 head 输入层而不是 backbone 末层：
  分割任务的最终输出由 neck 的 P3/P4/P5 共同决定，P5 单独用太粗（20×20），
  P3 单独用又太浅；三尺度平均既能覆盖细长杂草，又与"模型决策依据"直接对应。

用法（yolo 侧一次跑四个模型）：
  cd ~/MaizeProj
  python rtmdet_deploy/cam_heatmap.py --suite yolo --variant overall \
      --images datasets/maize/test/images --labels datasets/maize/test/labels \
      --out visualization/cam/overall
用法（RTMDet，rtmdet 环境）：
  /data3/zhengyuhan/conda/envs/rtmdet/bin/python rtmdet_deploy/cam_heatmap.py --suite rtmdet \
      --variant overall --images datasets/maize/test/images \
      --labels datasets/maize/test/labels --out visualization/cam/overall \
      --config mmdetection/configs/rtmdet/rtmdet-ins-tiny_maize_400e.py \
      --checkpoint mmdetection/runs/rtmdet-ins-tiny_maize_400e/epoch_400.pth
"""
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
# 红区大小开关：分位数越低，映射为饱和红色的像素占比越大。
# 99 -> 只有前 1% 像素全红（红区很小）；90 -> 前 10%；85 -> 前 15%。
PCTL = 90.0

YOLO_MODELS = [
    ("Ours", "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt"),
    ("YOLO26n-seg", "runs/maize811/baseline_811_s42/weights/best.pt"),
    ("YOLO11n-seg", "runs/contrast811/yolo11n-seg_811_s42/weights/best.pt"),
    ("YOLOv8n-seg", "runs/contrast811/yolov8n-seg_811_s42/weights/best.pt"),
]


# ---------------------------------------------------------------- CAM 核心
def multiscale_cam(feats, grads, size=IMGSZ):
    """feats/grads: 同层级的 [(1,C,h,w)]；每层做 Grad-CAM 后归一化再平均。"""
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
    """cls: (1, nc, N) 各类得分；返回标量 score 供 backward。"""
    if variant == "overall":
        s = cls.max(dim=1).values[0]                       # (N,)
    else:
        ci = 0 if variant == "maize" else 1
        s = cls[0, ci]
    k = min(topk, s.numel())
    return s.topk(k).values.sum()


def overlay(img_bgr, cam, alpha=ALPHA, sigma=BLUR_SIGMA, pctl=PCTL):
    cam = cv2.GaussianBlur(cam.astype(np.float32), (0, 0), sigma)
    # 定量指标用截断前的原始 CAM（对归一化/渲染参数不敏感，保证跨版本可比）
    cam_metric = cam
    ref = max(float(np.percentile(cam, pctl)), 1e-8)
    cam_n = np.clip(cam / ref, 0, 1)
    heat = cv2.applyColorMap(np.uint8(cam_n * 255), cv2.COLORMAP_JET)
    a = (alpha * cam_n)[..., None]
    out = img_bgr.astype(np.float32) * (1 - a) + heat.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8), cam_metric


def gt_weed_mask(label_path, size=IMGSZ):
    """YOLO-seg 多边形标签 -> weed(class 1) 的 GT 掩码（0/1）。"""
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
        # ultralytics 载入权重后会把 requires_grad 置 False，Grad-CAM 需要重新打开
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

            # 必须先 retain_grad 再做一次前向？—— pre_hook 已在上面的 net(x) 里登记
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


# ---------------------------------------------------------------- RTMDet
def run_rtmdet(args, imgs, out_dir):
    from mmdet.apis import init_detector

    model = init_detector(args.config, args.checkpoint, device="cuda:0")
    model.eval()
    name = "RTMDet-Ins-Tiny"
    sub = out_dir / name
    sub.mkdir(parents=True, exist_ok=True)
    print(f"\n===== {name} =====", flush=True)

    stats = []
    for i, p in enumerate(imgs):
        img = cv2.imread(str(p))
        x = torch.from_numpy(img).float().permute(2, 0, 1)[None]  # BGR uint8
        data = model.data_preprocessor({"inputs": [x[0]]}, False)
        xin = data["inputs"]

        model.zero_grad(set_to_none=True)
        feats = model.extract_feat(xin)
        for f in feats:
            f.retain_grad()
        outs = model.bbox_head(feats)
        cls_scores = outs[0]
        cls = torch.cat([c.sigmoid().flatten(2) for c in cls_scores], dim=2)

        s = score_from_cls(cls, args.variant)
        s.backward()

        # 只用 stride 8/16/32 三层，与 YOLO 的 P3/P4/P5 对齐
        cam = multiscale_cam(list(feats[:3]), [f.grad for f in feats[:3]])
        if cam is None:
            print(f"  [warn] {p.name}: CAM 为空")
            continue
        vis, cam_n = overlay(img, cam, pctl=args.pctl)
        cv2.imwrite(str(sub / p.name), vis)

        gm = gt_weed_mask(Path(args.labels) / (p.stem + ".txt"))
        if gm.sum() > 50:
            stats.append(dict(model=name, image=p.name,
                              weed_energy_ratio=float(cam_n[gm > 0].mean() / max(cam_n.mean(), 1e-8))))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(imgs)}", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["yolo", "rtmdet"])
    ap.add_argument("--variant", default="overall", choices=["overall", "weed", "maize"])
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--config")
    ap.add_argument("--checkpoint")
    ap.add_argument("--pctl", type=float, default=PCTL,
                    help="归一化分位数：越低红区越大（默认 90）")
    args = ap.parse_args()

    imgs = list_images(args.images)
    if args.limit:
        imgs = imgs[: args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"variant={args.variant}  images={len(imgs)}  out={out_dir}", flush=True)

    stats = run_yolo(args, imgs, out_dir) if args.suite == "yolo" else run_rtmdet(args, imgs, out_dir)

    if stats:
        jf = out_dir / f"_stats_{args.suite}_{args.variant}.json"
        jf.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print("STATS", jf)
    print("CAM_DONE", out_dir)


if __name__ == "__main__":
    main()
