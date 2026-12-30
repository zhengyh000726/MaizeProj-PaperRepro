# -*- coding: utf-8 -*-
"""Ultralytics-style annotation with per-instance colour shades.

The ONLY deviation from the original visualisation scripts is the colour
lookup: each instance receives a distinct shade from its class family instead
of one flat class colour. Mask blending, box width, label text, font scale,
drawing order, thresholds and GT-panel geometry are copied verbatim from

  * visualize_seg_comparison.py            (YOLO side -> ultralytics Results.plot)
  * rtmdet_deploy/visualize_rtmdet_v2.py  (RTMDet side, pixel-aligned replay of
                                           ~/YOLO26/ultralytics plotting)

so the mask geometry matches the published grid; only the hues differ.
Pass show_boxes=False to omit the detection boxes and class/confidence labels
for a clean instance-segmentation view; the mask blending path is untouched.
"""
import cv2
import numpy as np

from instance_palette import instance_color

LW = 2                 # line_width passed by visualize_seg_comparison.py
SF = LW / 3            # Annotator font scale
TF = max(LW - 1, 1)   # Annotator font thickness
GT_ALPHA = 0.45        # draw_gt_panel alpha
MASK_ALPHA = 0.5       # ultralytics Annotator.masks / v2 blend default

# Copied from visualize_rtmdet_v2.py (ultralytics Annotator BGR sets).
DARK_COLORS_BGR = {(235, 219, 11), (243, 243, 243), (183, 223, 0), (221, 111, 255),
                   (0, 237, 204), (68, 243, 0), (255, 255, 0), (179, 255, 1), (11, 255, 162)}
LIGHT_COLORS_BGR = {(255, 42, 4), (79, 68, 255), (255, 0, 189), (255, 180, 0),
                    (186, 0, 221), (0, 192, 38), (255, 36, 125), (104, 0, 123),
                    (108, 27, 255), (47, 109, 252), (104, 31, 17)}


def get_txt_color(color_bgr):
    """Verbatim copy of visualize_rtmdet_v2.get_txt_color."""
    c = tuple(int(v) for v in color_bgr)
    if c in DARK_COLORS_BGR:
        return (104, 31, 17)
    if c in LIGHT_COLORS_BGR:
        return (255, 255, 255)
    return (255, 255, 255)


def assign_colors(clss):
    """One BGR shade per instance, indexed by position in the input list.

    Shades are drawn from the class family in class-local order, exactly like
    instance_color() in instance_palette.py (farthest-point ordered in Lab).
    """
    counters = {0: 0, 1: 0}
    out = []
    for c in clss:
        c = int(c) % 2
        out.append(instance_color(c, counters[c]))
        counters[c] += 1
    return out


# --------------------------------------------------------------------------
# YOLO side: replay Results.plot() through the real ultralytics Annotator
# --------------------------------------------------------------------------
def annotate_yolo(img_bgr, r, colors, show_boxes=True):
    """Equivalent of r.plot(line_width=2, conf=0.25, retina_masks=True).

    colors: BGR list, one entry per mask / box (in prediction order).
    show_boxes=False skips the box_label() loop (boxes + confidence labels).
    """
    from ultralytics.utils.plotting import Annotator

    ann = Annotator(img_bgr.copy(), line_width=LW, pil=False, example=r.names)
    # Results.plot -> annotator.masks(pred_masks.data, colors=[...])
    if r.masks is not None:
        ann.masks(r.masks.data, colors=colors)  # alpha=0.5 handled internally
    boxes = r.boxes
    if show_boxes and boxes is not None:
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        n = len(cls)
        # Results.plot iterates reversed(pred_boxes): low score first, high on top
        for d in range(n - 1, -1, -1):
            label = f"{r.names[int(cls[d])]} {conf[d]:.2f}"
            ann.box_label(xyxy[d], label, color=colors[d])
    return ann.result()


# --------------------------------------------------------------------------
# RTMDet side: replay visualize_rtmdet_v2.draw_result() with custom colours
# --------------------------------------------------------------------------
def blend_masks_ultra(img_bgr, masks_bool, colors_bgr, alpha=MASK_ALPHA):
    """Verbatim copy of visualize_rtmdet_v2.blend_masks_ultra (cumprod path)."""
    if len(masks_bool) == 0:
        return img_bgr
    img = img_bgr.astype(np.float32) / 255.0
    colors = np.asarray(colors_bgr, dtype=np.float32) / 255.0
    m = np.stack(masks_bool, axis=0).astype(np.float32)
    masks_color = m[..., None] * (colors[:, None, None, :] * alpha)
    inv_alpha = (1.0 - m[..., None] * alpha).cumprod(axis=0)
    mcs = masks_color.max(axis=0)
    out = img * inv_alpha[-1] + mcs
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def annotate_rtmdet(img_bgr, pred, score_thr, colors_all,
                    names=("maize", "weed"), show_boxes=True):
    """Verbatim draw_result geometry from visualize_rtmdet_v2, custom colours.

    colors_all: BGR list indexed by the ORIGINAL prediction index.
    show_boxes=False skips the rectangle + class/confidence label loop.
    """
    scores = pred.scores.cpu().numpy()
    labels = pred.labels.cpu().numpy().astype(int)
    keep = np.where(scores >= score_thr)[0]

    masks_t = getattr(pred.masks, "masks", None)
    if masks_t is None:
        masks_t = getattr(pred.masks, "tensor", pred.masks)
    masks_np = masks_t.cpu().numpy() if masks_t is not None else None

    vis = img_bgr.copy()
    if masks_np is not None and len(keep) > 0:
        colors_bgr = [colors_all[i] for i in keep]
        masks_bool = [masks_np[i] > 0.5 for i in keep]
        vis = blend_masks_ultra(vis, masks_bool, colors_bgr)

    if not show_boxes:
        return vis
    bboxes = pred.bboxes.cpu().numpy()
    h_img, w_img = vis.shape[:2]
    for i in keep[::-1]:
        x1, y1, x2, y2 = bboxes[i].astype(int)
        cls = int(labels[i])
        color = colors_all[i]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color,
                      thickness=LW, lineType=cv2.LINE_AA)
        name = names[cls] if cls < len(names) else str(cls)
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


# --------------------------------------------------------------------------
# GT side: replay visualize_seg_comparison.draw_gt_panel() with custom colours
# --------------------------------------------------------------------------
def gt_polygons(label_path, size):
    """Parse YOLO-seg polygons -> [(cls, int32 Nx2 points)] in pixel coords."""
    from pathlib import Path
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


def draw_gt_panel(img_bgr, label_path, class_names, alpha=GT_ALPHA):
    """Verbatim geometry of draw_gt_panel(), colour replaced by instance shades."""
    polys = gt_polygons(label_path, img_bgr.shape[:2])
    colors = assign_colors([c for c, _ in polys])
    overlay = img_bgr.copy()
    for (cls, pts), color in zip(polys, colors):
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(img_bgr, [pts], True, color, 2)
        if class_names and 0 <= cls < len(class_names):
            x, y = pts[:, 0].min(), pts[:, 1].min()
            cv2.putText(img_bgr, class_names[cls],
                        (max(0, int(x)), max(16, int(y) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img_bgr, class_names[cls],
                        (max(0, int(x)), max(16, int(y) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    vis = cv2.addWeighted(overlay, alpha, img_bgr, 1 - alpha, 0)
    for (_, pts), color in zip(polys, colors):
        cv2.polylines(vis, [pts], True, color, 2)
    return vis
