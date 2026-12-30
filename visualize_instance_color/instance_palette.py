# -*- coding: utf-8 -*-
"""Instance-aware colouring for the maize/weed segmentation visualisation.

Design goal (reviewer's suggestion)
-----------------------------------
Instead of one flat colour per class (= semantic segmentation look), every
instance receives a *distinct shade inside its own class family*:

    maize (class 0) -> red family   (scarlet / crimson / orange-red ...)
    weed  (class 1) -> blue family  (azure / blue / blue-violet ...)

Red and blue sit on opposite (cold/warm) poles of the hue circle, so the two
classes are unmistakable at a glance. Both maize seedlings and weeds are green
in the original images, therefore green and green-adjacent hues are strictly
excluded. In OpenCV HSV (H in 0..179) green occupies roughly H = 33..90; with
a safety margin we treat H = 30..100 as forbidden and only use

    red family   H = 0..14     (hue   0..28 deg)
    blue family  H = 110..135  (hue 220..270 deg)

The whole H = 15..109 arc (yellow, yellow-green, green, cyan, violet) is
skipped, leaving a hue gap of ~168 deg between the two families.

Colours inside a family are ordered by a greedy farthest-point sampling in
CIE Lab, hence the first k instances always get the k most perceptually
separated shades. This makes adjacent instances visually distinguishable
while staying unmistakably in the same hue family.
"""
import itertools

import cv2
import numpy as np

# OpenCV HSV: H 0..179, S 0..255, V 0..255
# Forbidden band = H 30..100 (yellow-green -> green -> cyan); both families
# are placed on either side of it, as far apart as the hue circle allows.
RED_H = list(range(0, 9))         # 0..8    -> hue   0..16 deg (pure red / scarlet / coral)
BLUE_H = list(range(108, 127))    # 108..126 -> hue 216..252 deg (azure / pure blue)
# The background is grey-brown soil with dried straw, so blue must stay
# reasonably BRIGHT: dark blue would blend into the shaded soil. Red keeps a
# wider value range because it is already complementary to the green foliage.
# Keep saturation high: low-saturation red-orange turns into muddy ochre that
# blends into the grey-brown soil and can be misread as a weed shade.
RED_S, RED_V = [225, 240, 255], [170, 205, 235, 255]
BLUE_S, BLUE_V = [170, 205, 235, 255], [195, 225, 255]

ALPHA = 0.65          # mask opacity
OUTLINE_FACTOR = 0.62 # contour is a darker shade of the same instance colour
MIN_AREA = 20         # ignore tiny mask fragments

CLASS_TAG = {0: "M", 1: "W"}
SEED_BGR = {0: (40, 40, 235), 1: (235, 70, 45)}  # canonical red / blue (BGR)


def _hsv2bgr(h, s, v):
    bgr = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(x) for x in bgr)


def _lab(bgr):
    arr = np.uint8([[list(bgr)]])
    return cv2.cvtColor(arr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float64)


def _farthest_order(cands, seed):
    """Greedy max-min ordering in Lab space (farthest-point sampling)."""
    labs = np.stack([_lab(c) for c in cands])
    n = len(cands)
    order = [seed]
    used = np.zeros(n, dtype=bool)
    used[seed] = True
    dmin = np.linalg.norm(labs - labs[seed], axis=1)
    dmin[used] = -1.0
    while len(order) < n:
        j = int(np.argmax(dmin))
        order.append(j)
        used[j] = True
        dmin = np.minimum(dmin, np.linalg.norm(labs - labs[j], axis=1))
        dmin[used] = -1.0
    return order


def _build_family(hues, seed_bgr, s_vals, v_vals):
    cands, seen = [], set()
    for h, s, v in itertools.product(hues, s_vals, v_vals):
        c = _hsv2bgr(h, s, v)
        if c not in seen:
            seen.add(c)
            cands.append(c)
    seed = min(range(len(cands)),
               key=lambda i: np.linalg.norm(np.asarray(cands[i], float)
                                            - np.asarray(seed_bgr, float)))
    return [cands[i] for i in _farthest_order(cands, seed)]


FAMILIES = {
    0: _build_family(RED_H, SEED_BGR[0], RED_S, RED_V),
    1: _build_family(BLUE_H, SEED_BGR[1], BLUE_S, BLUE_V),
}


def instance_color(cls, idx):
    """BGR colour of the idx-th instance of class cls."""
    fam = FAMILIES[int(cls) % 2]
    return fam[int(idx) % len(fam)]


def outline_color(bgr):
    return tuple(int(x * OUTLINE_FACTOR) for x in bgr)


def _text_color(bgr):
    b, g, r = bgr
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return (25, 25, 25) if lum > 150 else (255, 255, 255)


def _contours(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cnts


def render_instances(img_bgr, instances, alpha=ALPHA, index_labels=True,
                     contour_px=1):
    """Overlay instance masks with per-instance shades of the class family.

    Parameters
    ----------
    img_bgr : HxWx3 uint8 BGR image
    instances : iterable of dict with keys 'cls' (int) and 'mask' (HxW 0/1)
    alpha : mask opacity
    index_labels : draw a small M#/W# tag at each instance's top-left corner
    contour_px : thickness of the instance contour line

    Returns
    -------
    HxWx3 uint8 BGR image
    """
    h, w = img_bgr.shape[:2]

    items = []
    for it in instances:
        m = np.asarray(it["mask"])
        if m.shape[:2] != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h),
                           interpolation=cv2.INTER_NEAREST)
        m = (m > 0).astype(np.uint8)
        area = int(m.sum())
        if area < MIN_AREA:
            continue
        items.append((area, int(it["cls"]) % 2, m))

    # Large instances first, small ones on top so they are never hidden.
    items.sort(key=lambda x: -x[0])
    counters = {0: 0, 1: 0}
    assigns = []
    for area, cls, m in items:
        idx = counters[cls]
        counters[cls] += 1
        assigns.append((cls, idx, m))

    overlay = img_bgr.copy()
    for cls, idx, m in assigns:
        cnts = _contours(m)
        if cnts:
            cv2.fillPoly(overlay, cnts, instance_color(cls, idx))
    vis = cv2.addWeighted(overlay, alpha, img_bgr, 1 - alpha, 0)

    for cls, idx, m in assigns:
        col = instance_color(cls, idx)
        cnts = _contours(m)
        if not cnts:
            continue
        cv2.polylines(vis, cnts, True, outline_color(col),
                      contour_px, cv2.LINE_AA)
        if index_labels:
            main = max(cnts, key=cv2.contourArea)
            x, y, _, _ = cv2.boundingRect(main)
            tag = CLASS_TAG[cls] + str(idx + 1)
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            lx = max(0, min(x, w - tw - 5))
            ly = max(0, min(y, h - th - 5))
            cv2.rectangle(vis, (lx, ly), (lx + tw + 4, ly + th + 4),
                          col, -1, cv2.LINE_AA)
            cv2.putText(vis, tag, (lx + 2, ly + th + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, _text_color(col),
                        1, cv2.LINE_AA)
    return vis


def gt_instances(label_path, size):
    """Parse a YOLO-seg polygon label into per-instance masks.

    size may be an int (square image) or an (h, w) tuple.
    """
    from pathlib import Path
    h, w = (size, size) if isinstance(size, int) else size
    out = []
    p = Path(label_path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) < 7:
            continue
        cls = int(float(v[0]))
        pts = np.asarray([float(x) for x in v[1:]], dtype=np.float32)
        pts = pts[: (len(pts) // 2) * 2].reshape(-1, 2)
        m = np.zeros((h, w), np.uint8)
        q = pts.copy()
        q[:, 0] *= w
        q[:, 1] *= h
        cv2.fillPoly(m, [q.round().astype(np.int32)], 1)
        out.append(dict(cls=cls, mask=m))
    return out


if __name__ == "__main__":
    def _hue(bgr):
        return int(cv2.cvtColor(np.uint8([[list(bgr)]]), cv2.COLOR_BGR2HSV)[0, 0, 0])

    hues = {cls: [_hue(c) for c in fam] for cls, fam in FAMILIES.items()}
    for cls, fam in FAMILIES.items():
        print(f"family {cls}: {len(fam)} shades, H {min(hues[cls])}..{max(hues[cls])}, "
              f"first 8 {fam[:8]}")
    # 1) green / green-adjacent safety check over every shade
    bad = [(cls, c) for cls, fam in FAMILIES.items() for c in fam
           if (lambda b, g, r: g > r * 1.02 and g > b * 1.10)(*c)]
    print("green-ish shades:", len(bad), bad[:10])
    assert not bad, "green or green-adjacent colour found"
    # 2) forbidden hue band must be empty
    assert all(not (30 <= h <= 100) for hs in hues.values() for h in hs)
    # 3) the two families must be nearly opposite on the hue circle
    gap = min(min(abs(a - b), 180 - abs(a - b))
              for a in hues[0] for b in hues[1])
    centre = min(abs(np.mean(hues[0]) - np.mean(hues[1])),
                 180 - abs(np.mean(hues[0]) - np.mean(hues[1])))
    print(f"minimum circular hue gap between classes: {gap} OpenCV-H ({gap * 2} deg)")
    print(f"centre-to-centre opposition: {centre:.1f} OpenCV-H ({centre * 2:.0f} deg)")
    assert gap >= 45 and centre >= 65, "class families are not separable enough"
