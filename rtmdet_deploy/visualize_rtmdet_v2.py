# -*- coding: utf-8 -*-
"""
RTMDet-Ins 测试集可视化 v2 —— 与 ultralytics Results.plot() 风格逐像素对齐
==========================================================================
复刻 ~/YOLO26/ultralytics/utils/plotting.py 的绘制逻辑:
  1. 掩码: 类别色(RGB 调色板) alpha=0.5, 多实例按 cumprod 累积混合(masks() torch 路径)
  2. 框:   线宽 lw=2, 类别色矩形
  3. 标签: 类别色填充条 + get_txt_color 自适应文字色(浅底黑字/深底白字),
           文本 "类名 置信度", sf=lw/3, tf=lw-1, 框按置信度倒序绘制
  4. 不画掩码轮廓线(与 ultralytics r.plot() 一致)

用法(conda rtmdet 环境, 在 mmdetection 根目录):
    python ../rtmdet_deploy/visualize_rtmdet_v2.py \
        --config configs/rtmdet/rtmdet-ins-tiny_maize_400e.py \
        --checkpoint runs/rtmdet-ins-tiny_maize_400e/epoch_400.pth \
        --images ../datasets/maize/test/images \
        --out ../visualization/rtmdet-ins-tiny_v2 --conf 0.25
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from mmengine.config import Config
from mmdet.apis import init_detector, inference_detector


# ---------- 与 ultralytics Colors().palette 完全一致的 RGB 调色板 ----------
def build_palette_rgb():
    try:
        from ultralytics.utils.plotting import Colors
        return [tuple(int(x) for x in c) for c in Colors().palette]  # RGB
    except Exception:
        hexs = ["042AFF", "0BDBEB", "F3F3F3", "00DFB7", "111F68", "FF6FDD",
                "FF444F", "CCED00", "00F344", "BD00FF"]
        return [tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) for c in hexs]


PALETTE_RGB = build_palette_rgb()
# ultralytics Annotator 中 dark/light 集合为 BGR
DARK_COLORS_BGR = {(235, 219, 11), (243, 243, 243), (183, 223, 0), (221, 111, 255),
                   (0, 237, 204), (68, 243, 0), (255, 255, 0), (179, 255, 1), (11, 255, 162)}
LIGHT_COLORS_BGR = {(255, 42, 4), (79, 68, 255), (255, 0, 189), (255, 180, 0),
                    (186, 0, 221), (0, 192, 38), (255, 36, 125), (104, 0, 123),
                    (108, 27, 255), (47, 109, 252), (104, 31, 17)}
CLASS_NAMES = ("maize", "weed")
ALPHA = 0.5   # ultralytics Annotator.masks 默认 alpha
LW = 2        # visualize_seg_comparison.py 传入的 line_width
SF = LW / 3   # font scale
TF = max(LW - 1, 1)  # font thickness


def get_txt_color(color_bgr):
    """复刻 Annotator.get_txt_color。"""
    if tuple(int(v) for v in color_bgr) in DARK_COLORS_BGR:
        return (104, 31, 17)
    if tuple(int(v) for v in color_bgr) in LIGHT_COLORS_BGR:
        return (255, 255, 255)
    return (255, 255, 255)


def blend_masks_ultra(img_bgr, masks_bool, colors_bgr, alpha=ALPHA):
    """复刻 Annotator.masks() 的 torch 路径(cumprod 累积混合), 输入输出均为 BGR uint8。"""
    if len(masks_bool) == 0:
        return img_bgr
    img = img_bgr.astype(np.float32) / 255.0
    colors = np.asarray(colors_bgr, dtype=np.float32) / 255.0     # (n,3) BGR
    m = np.stack(masks_bool, axis=0).astype(np.float32)           # (n,h,w)
    masks_color = m[..., None] * (colors[:, None, None, :] * alpha)  # (n,h,w,3)
    inv_alpha = (1.0 - m[..., None] * alpha).cumprod(axis=0)      # (n,h,w,1)
    mcs = masks_color.max(axis=0)                                 # (h,w,3)
    out = img * inv_alpha[-1] + mcs
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def draw_result(img_bgr, pred, score_thr=0.25):
    """按 ultralytics Results.plot() 逻辑绘制, 返回 BGR 图。"""
    scores = pred.scores.cpu().numpy()
    labels = pred.labels.cpu().numpy()
    keep = np.where(scores >= score_thr)[0]

    masks_t = getattr(pred.masks, "masks", None)
    if masks_t is None:
        masks_t = getattr(pred.masks, "tensor", pred.masks)  # pred.masks 可能直接是 Tensor
    masks_np = masks_t.cpu().numpy() if masks_t is not None else None

    vis = img_bgr.copy()

    # ---- 1. 掩码(先画, 同 ultralytics 先 masks 后 boxes) ----
    if masks_np is not None and len(keep) > 0:
        colors_bgr = [tuple(reversed(PALETTE_RGB[int(labels[i]) % len(PALETTE_RGB)])) for i in keep]
        masks_bool = [masks_np[i] > 0.5 for i in keep]
        vis = blend_masks_ultra(vis, masks_bool, colors_bgr)

    # ---- 2. 框 + 标签(倒序绘制, 高分在最上层) ----
    bboxes = pred.bboxes.cpu().numpy()
    h_img, w_img = vis.shape[:2]
    for i in keep[::-1]:
        x1, y1, x2, y2 = bboxes[i].astype(int)
        cls = int(labels[i])
        color = tuple(reversed(PALETTE_RGB[cls % len(PALETTE_RGB)]))  # BGR
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness=LW, lineType=cv2.LINE_AA)
        name = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else str(cls)
        label = f"{name} {scores[i]:.2f}"
        w, h = cv2.getTextSize(label, 0, fontScale=SF, thickness=TF)[0]
        h += 3
        outside = y1 >= h
        p1x, p1y = x1, y1
        if p1x > w_img - w:
            p1x = w_img - w
        p2 = (p1x + w, p1y - h if outside else p1y + h)
        cv2.rectangle(vis, (p1x, p1y), p2, color, -1, cv2.LINE_AA)
        ty = p1y - 2 if outside else p1y + h - 1
        cv2.putText(vis, label, (p1x, ty), 0, SF, get_txt_color(color),
                    thickness=TF, lineType=cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="../visualization/rtmdet-ins-tiny_v2")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    model = init_detector(args.config, args.checkpoint, device="cuda:0")
    model.cfg.test_dataloader.dataset.test_mode = True

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_files = sorted(p for p in Path(args.images).iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    print(f"共 {len(img_files)} 张图, conf={args.conf}, 输出到 {out_dir}")
    for i, f in enumerate(img_files):
        img = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_COLOR)
        result = inference_detector(model, str(f))
        vis = draw_result(img, result.pred_instances, args.conf)
        cv2.imencode(f.suffix, vis)[1].tofile(str(out_dir / f.name))
        if (i + 1) % 20 == 0:
            print(f"  已完成 {i + 1}/{len(img_files)}")
    print("完成！")


if __name__ == "__main__":
    main()
