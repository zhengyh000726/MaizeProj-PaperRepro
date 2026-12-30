# -*- coding: utf-8 -*-
"""Ultralytics-style annotation with per-instance colour shades.

The ONLY deviation from the original visualisation scripts is the colour
lookup: each instance receives a distinct shade from its class family instead
of one flat class colour. Mask blending, box width, label text, font scale,
drawing order, thresholds and GT-panel geometry are copied verbatim from

  * visualize_seg_comparison.py            (YOLO side -> ultralytics Results.plot)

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

# Ultralytics Annotator BGR colour sets.
DARK_COLORS_BGR = {(235, 219, 11), (243, 243, 243), (183, 223, 0), (221, 111, 255),
                   (0, 237, 204), (68, 243, 0), (255, 255, 0), (179, 255, 1), (11, 255, 162)}
LIGHT_COLORS_BGR = {(255, 42, 4), (79, 68, 255), (255, 0, 189), (255, 180, 0),
                    (186, 0, 221), (0, 192, 38), (255, 36, 125), (104, 0, 123),
                    (108, 27, 255), (47, 109, 252), (104, 31, 17)}


def get_txt_color(color_bgr):
    """Return a readable text colour for the given BGR background."""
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
