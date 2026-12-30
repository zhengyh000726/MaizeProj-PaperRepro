# -*- coding: utf-8 -*-
"""Instance-aware visualisation for the YOLO-side models (+ GT panel).

Identical to visualize_seg_comparison.py in weights, prediction parameters
and mask drawing (ultralytics Results.plot: alpha 0.5 mask blending, reversed
drawing order). The only change is the colour lookup: each instance gets a
distinct shade of its class family (maize=red, weed=blue).
Use --no-boxes to drop the detection boxes and class/confidence labels.

Run on the server with the yolo26 environment:
    cd /home/zhengyuhan/MaizeProj
    ~/miniconda3/envs/yolo26/bin/python visualize_instance_color/vis_yolo_instances.py \
        --device cuda:2 --out visualization/instance_color
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# The weights contain custom modules (PSCABlock / PGSA) that only exist in
# this project's ultralytics tree; the yolo26 env otherwise resolves ultralytics
# to the separate ~/YOLO26 checkout.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from ultra_style import annotate_yolo, assign_colors, draw_gt_panel  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# panel name -> weights. The paper's test-set numbers come from
# LSKAwithC2PSCA_811_s42, so pass --fuse-weights to that checkpoint for the
# final figure. The default fuse_811_s42 is a legacy run kept only to reproduce
# the historical visualization/fuse panel; it is NOT used in the paper.
MODELS = [
    ("fuse(Ours)",     "runs/maize811/fuse_811_s42/weights/best.pt"),
    ("yolo26n-seg",    "runs/maize811/baseline_811_s42/weights/best.pt"),
    ("yolov8n-seg",    "runs/contrast811/yolov8n-seg_811_s42/weights/best.pt"),
    ("yolo11n-seg",    "runs/contrast811/yolo11n-seg_811_s42/weights/best.pt"),
]


def list_images(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXTS)


def imread_unicode(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def save_unicode(p, img):
    cv2.imencode(p.suffix, img)[1].tofile(str(p))


def render_gt(img_path, labels_dir, out_dir):
    img = imread_unicode(img_path)
    if img is None:
        return 0
    lp = Path(labels_dir) / (img_path.stem + ".txt")
    vis = draw_gt_panel(img, lp, ["maize", "weed"])
    save_unicode(out_dir / img_path.name, vis)
    from ultra_style import gt_polygons
    return len(gt_polygons(lp, img.shape[:2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="datasets/maize/test/images")
    ap.add_argument("--labels", default="datasets/maize/test/labels")
    ap.add_argument("--out", default="visualization/instance_color")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--no-gt", action="store_true")
    ap.add_argument("--no-boxes", action="store_true",
                    help="omit detection boxes and class/confidence labels")
    ap.add_argument("--models-only", default="",
                    help="comma separated panel names to run; empty = all")
    ap.add_argument("--fuse-weights", default="",
                    help="override the fuse(Ours) checkpoint, e.g. "
                         "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt")
    args = ap.parse_args()

    from ultralytics import YOLO

    img_dir = Path(args.images)
    if not img_dir.is_absolute():
        img_dir = ROOT / img_dir
    labels_dir = Path(args.labels)
    if not labels_dir.is_absolute():
        labels_dir = ROOT / labels_dir
    out_root = Path(args.out)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    imgs = list_images(img_dir)
    print(f"images={len(imgs)}  out={out_root}  device={args.device}", flush=True)

    if not args.no_gt:
        gt_dir = out_root / "GT"
        gt_dir.mkdir(parents=True, exist_ok=True)
        tot = 0
        for p in imgs:
            tot += render_gt(p, labels_dir, gt_dir)
        print(f"[GT] done, {len(imgs)} images, {tot} instances", flush=True)

    wanted = set(s.strip() for s in args.models_only.split(",") if s.strip())
    todo = [(n, w) for n, w in MODELS if not wanted or n in wanted]
    if args.fuse_weights:
        todo = [(n, args.fuse_weights if n == "fuse(Ours)" else w)
                for n, w in todo]
        print(f"[override] fuse(Ours) weights -> {args.fuse_weights}", flush=True)
    for name, wrel in todo:
        wp = Path(wrel)
        if not wp.is_absolute():
            wp = ROOT / wp
        if not wp.exists():
            print(f"[skip] {name}: missing {wp}", flush=True)
            continue
        sub = out_root / name
        sub.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(wp))
        results = model.predict(
            source=[str(p) for p in imgs], conf=args.conf, iou=args.iou,
            imgsz=args.imgsz, device=args.device, retina_masks=True,
            max_det=args.max_det, stream=True, verbose=False, save=False)
        n_img, n_inst = 0, 0
        for r in results:
            img = imread_unicode(Path(r.path))
            clss = (r.boxes.cls.cpu().numpy().astype(int)
                    if r.boxes is not None else [])
            colors = assign_colors(clss)
            vis = annotate_yolo(img, r, colors, show_boxes=not args.no_boxes)
            save_unicode(sub / Path(r.path).name, vis)
            n_img += 1
            n_inst += len(clss)
            if n_img % 30 == 0:
                print(f"  [{name}] {n_img}/{len(imgs)}", flush=True)
        print(f"[{name}] done, {n_img} images, {n_inst} instances -> {sub}",
              flush=True)


if __name__ == "__main__":
    main()
