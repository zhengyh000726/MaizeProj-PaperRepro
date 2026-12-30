# -*- coding: utf-8 -*-
"""
实例分割测试集可视化对比脚本
====================================
在测试集上分别运行多个 YOLO-seg 模型（缝合模型 / YOLO26n-seg / YOLOv8n-seg / YOLO11n-seg），
将每个模型的预测可视化结果保存到 visualization/<模型名>/ 文件夹中，
并可选生成同一张图片在四个模型下的横向拼接对比图（visualization/_comparison_grid/）。

使用方法（在项目根目录执行）:
    python visualize_seg_comparison.py \
        --data-root D:/datasets/my_test \
        --images test/images \
        --model my_fusion=D:/weights/fusion_seg.pt \
        --model yolo26n-seg=D:/weights/yolo26n-seg.pt \
        --model yolov8n-seg=D:/weights/yolov8n-seg.pt \
        --model yolo11n-seg=D:/weights/yolo11n-seg.pt \
        --conf 0.25 --grid

也可以直接修改下方 DEFAULT_CONFIG 后不带参数运行。
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

# ---------------- 默认配置（按需修改） ----------------
DEFAULT_CONFIG = {
    # 数据集根目录
    "data_root": r"D:/datasets/my_dataset",
    # 测试集图片相对 data_root 的路径（也可以直接给绝对路径）
    "images": "test/images",
    # 模型列表: (输出文件夹名, 权重路径)
    "models": [
        ("my_fusion",   r"D:/weights/fusion_seg.pt"),      # 你的缝合模型
        ("yolo26n-seg", r"D:/weights/yolo26n-seg.pt"),
        ("yolov8n-seg", r"D:/weights/yolov8n-seg.pt"),
        ("yolo11n-seg", r"D:/weights/yolo11n-seg.pt"),
    ],
    # 输出根目录
    "out_dir": "visualization",
    # 推理参数
    "conf": 0.25,          # 置信度阈值
    "iou": 0.7,            # NMS IoU 阈值
    "imgsz": 640,          # 推理尺寸
    "device": "0",         # "0" 用第一块 GPU，"cpu" 用 CPU
    "retina_masks": True,  # True: 掩码贴原图分辨率，可视化更精细
    "line_width": 2,       # 检测框/掩码轮廓线宽
    "max_det": 300,
    # 额外功能
    "grid": False,         # True: 生成四模型横向拼接对比图
    "grid_max_images": 0,  # 拼接对比图最多处理多少张图，0 = 全部
    "classes": None,       # 只可视化指定类别，如 [0, 2]；None = 全部类别
}
# ------------------------------------------------------


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# GT 面板各类别绘制颜色：直接取自 ultralytics 的 Colors 调色板，
# 与模型预测掩码/框的类别配色保持一致（palette 为 RGB，绘制时用 BGR）
def _build_gt_palette():
    try:
        from ultralytics.utils.plotting import Colors
        return [tuple(reversed(c)) for c in Colors().palette]  # RGB -> BGR
    except Exception:
        return [(255, 42, 4), (235, 219, 11), (243, 243, 243), (183, 223, 0),
                (104, 31, 17), (221, 111, 255), (79, 68, 255), (0, 237, 204)]

GT_PALETTE = _build_gt_palette()


def draw_gt_panel(img_path: Path, labels_dir: Path, class_names, alpha=0.45):
    """在原图上绘制 GT 多边形掩码，返回 BGR 图；无标签则返回原图。"""
    import cv2
    import numpy as np

    img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8),
                       cv2.IMREAD_COLOR)  # 兼容中文/特殊文件名
    if img is None:
        return None
    label_file = labels_dir / (img_path.stem + ".txt")
    if not label_file.exists():
        return img

    h, w = img.shape[:2]
    overlay = img.copy()
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 9:  # seg 标签至少 class + 4 个坐标
            continue
        cls = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
        pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= w
        pts[:, 1] *= h
        pts = pts.astype(np.int32)
        color = GT_PALETTE[cls % len(GT_PALETTE)]
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)
        if class_names and 0 <= cls < len(class_names):
            x, y = pts[:, 0].min(), pts[:, 1].min()
            cv2.putText(img, class_names[cls], (max(0, int(x)), max(16, int(y) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, class_names[cls], (max(0, int(x)), max(16, int(y) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    # 轮廓线再画一遍不透明，保证清晰
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 9:
            continue
        cls = int(float(parts[0]))
        pts = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= w; pts[:, 1] *= h
        cv2.polylines(img, [pts.astype(np.int32)], True,
                      GT_PALETTE[cls % len(GT_PALETTE)], 2)
    return img


def parse_args():
    p = argparse.ArgumentParser(description="YOLO-seg 测试集多模型可视化对比")
    p.add_argument("--data-root", default=DEFAULT_CONFIG["data_root"], help="数据集根目录")
    p.add_argument("--images", default=DEFAULT_CONFIG["images"],
                   help="测试集图片目录（相对 data-root 或绝对路径）")
    p.add_argument("--model", action="append", default=[],
                   metavar="NAME=WEIGHTS", help="模型配置，格式 名称=权重路径，可重复多次")
    p.add_argument("--out-dir", default=DEFAULT_CONFIG["out_dir"], help="输出根目录")
    p.add_argument("--conf", type=float, default=DEFAULT_CONFIG["conf"])
    p.add_argument("--iou", type=float, default=DEFAULT_CONFIG["iou"])
    p.add_argument("--imgsz", type=int, default=DEFAULT_CONFIG["imgsz"])
    p.add_argument("--device", default=DEFAULT_CONFIG["device"])
    p.add_argument("--retina-masks", action="store_true", default=DEFAULT_CONFIG["retina_masks"])
    p.add_argument("--line-width", type=int, default=DEFAULT_CONFIG["line_width"])
    p.add_argument("--grid", action="store_true", help="生成多模型横向拼接对比图")
    p.add_argument("--grid-max-images", type=int, default=DEFAULT_CONFIG["grid_max_images"])
    p.add_argument("--gt-images", default=None,
                   help="GT 面板使用的原图目录（默认: 测试集图片目录本身）")
    p.add_argument("--gt-labels", default=None,
                   help="GT 标签目录（默认: 将图片目录路径中的 images 替换为 labels）")
    p.add_argument("--names", default="maize,weed",
                   help="类别名，逗号分隔，用于 GT 面板标注；设为空串则不显示类别名")
    args = p.parse_args()

    models = []
    if args.model:
        for item in args.model:
            name, _, w = item.partition("=")
            if not name or not w:
                raise ValueError(f"--model 参数格式错误: {item}，应为 NAME=权重路径")
            models.append((name.strip(), w.strip()))
    else:
        models = DEFAULT_CONFIG["models"]

    return args, models


def collect_images(images_dir: Path):
    imgs = sorted(p for p in images_dir.rglob("*")
                  if p.suffix.lower() in IMG_EXTS)
    return imgs


def run_one_model(name: str, weights: str, img_paths, save_dir: Path, cfg):
    """运行单个模型的推理并把可视化结果存到 save_dir。"""
    save_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(weights)
    print(f"\n===== [{name}] 开始推理，共 {len(img_paths)} 张图，权重: {weights} =====")

    results = model.predict(
        source=[str(p) for p in img_paths],
        conf=cfg["conf"],
        iou=cfg["iou"],
        imgsz=cfg["imgsz"],
        device=cfg["device"],
        retina_masks=cfg["retina_masks"],
        line_width=cfg["line_width"],
        max_det=cfg["max_det"],
        classes=cfg["classes"],
        stream=True,       # 流式处理，避免大测试集显存/内存爆掉
        verbose=False,
        save=False,        # 自己逐张保存，避免被 ultralytics 的 runs_dir 重定向
    )

    import cv2
    n = 0
    for r in results:
        im = r.plot(line_width=cfg["line_width"], conf=cfg["conf"],
                    retina_masks=cfg["retina_masks"])  # BGR ndarray
        out_path = save_dir / Path(r.path).name
        cv2.imencode(Path(r.path).suffix, im)[1].tofile(str(out_path))
        n += 1
        if n % 50 == 0:
            print(f"  [{name}] 已完成 {n}/{len(img_paths)}")
    print(f"  [{name}] 完成，结果保存在: {save_dir}")
    return n


def make_grids(model_dirs, out_root: Path, max_images: int,
               gt_images_dir=None, gt_labels_dir=None, class_names=None):
    """
    将同一张图片在多个模型下的可视化结果横向拼接成对比图。
    若提供 GT 目录，则在最左侧额外加入 GT 面板作为参照。
    以第一个模型文件夹中的图片清单为准，其余模型缺失时用灰色占位。
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("未安装 Pillow，跳过拼接对比图。pip install pillow 后重试。")
        return

    grid_dir = out_root / "_comparison_grid"
    grid_dir.mkdir(parents=True, exist_ok=True)

    ref_dir = model_dirs[0][1]
    ref_imgs = sorted(p for p in ref_dir.glob("*") if p.suffix.lower() in IMG_EXTS)
    if max_images > 0:
        ref_imgs = ref_imgs[:max_images]

    print(f"\n===== 生成拼接对比图，共 {len(ref_imgs)} 张 =====")
    for i, ref in enumerate(ref_imgs):
        panels = []
        # GT 面板（最左侧）
        if gt_images_dir is not None:
            gt_src = gt_images_dir / ref.name
            if gt_src.exists() and gt_labels_dir is not None:
                gt_arr = draw_gt_panel(gt_src, gt_labels_dir, class_names)
                if gt_arr is not None:
                    import cv2
                    gt_rgb = cv2.cvtColor(gt_arr, cv2.COLOR_BGR2RGB)
                    panels.append(("GT", Image.fromarray(gt_rgb)))
                else:
                    panels.append(("GT", None))
            else:
                panels.append(("GT", None))

        for name, mdir in model_dirs:
            f = mdir / ref.name
            if f.exists():
                panels.append((name, Image.open(f).convert("RGB")))
            else:
                panels.append((name, None))

        valid = [im for _, im in panels if im is not None]
        if not valid:
            continue
        # 以第一张有效图为准统一缩放
        tw, th = valid[0].size
        scale_h = 480  # 每个面板统一缩到高 480，避免拼接图过大
        scale = scale_h / th
        tw2, th2 = int(tw * scale), scale_h

        label_bar = 28
        canvas = Image.new("RGB", (tw2 * len(panels), th2 + label_bar), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for j, (name, im) in enumerate(panels):
            x0 = j * tw2
            if im is not None:
                canvas.paste(im.resize((tw2, th2)), (x0, label_bar))
            else:
                draw.rectangle([x0, label_bar, x0 + tw2 - 1, label_bar + th2 - 1],
                               fill=(220, 220, 220))
            draw.text((x0 + 8, 6), name, fill=(0, 0, 0))

        out_path = grid_dir / ref.name
        canvas.save(out_path, quality=95)
        if (i + 1) % 20 == 0:
            print(f"  拼接对比图 {i + 1}/{len(ref_imgs)}")

    print(f"  拼接对比图完成，保存在: {grid_dir}")


def main():
    args, models = parse_args()

    images_dir = Path(args.images)
    if not images_dir.is_absolute():
        images_dir = Path(args.data_root) / images_dir
    if not images_dir.exists():
        raise FileNotFoundError(f"测试集图片目录不存在: {images_dir}")

    img_paths = collect_images(images_dir)
    if not img_paths:
        raise FileNotFoundError(f"目录中没有图片: {images_dir}")
    print(f"测试集图片目录: {images_dir}，共 {len(img_paths)} 张图")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = {
        "conf": args.conf, "iou": args.iou, "imgsz": args.imgsz,
        "device": args.device, "retina_masks": args.retina_masks,
        "line_width": args.line_width, "max_det": DEFAULT_CONFIG["max_det"],
        "classes": DEFAULT_CONFIG["classes"],
    }

    # 校验权重文件是否存在，缺的直接跳过并警告
    todo = []
    for name, w in models:
        if not Path(w).exists():
            print(f"[警告] 权重不存在，跳过模型 {name}: {w}")
        else:
            todo.append((name, w))
    if not todo:
        raise FileNotFoundError("没有任何可用的模型权重")

    model_dirs = []
    for name, w in todo:
        save_dir = out_root / name
        run_one_model(name, w, img_paths, save_dir, cfg)
        model_dirs.append((name, save_dir))

    if args.grid:
        # 解析 GT 目录
        gt_images_dir = Path(args.gt_images) if args.gt_images else images_dir
        if not gt_images_dir.is_absolute():
            gt_images_dir = Path(args.data_root) / gt_images_dir
        if args.gt_labels:
            gt_labels_dir = Path(args.gt_labels)
            if not gt_labels_dir.is_absolute():
                gt_labels_dir = Path(args.data_root) / gt_labels_dir
        else:
            # 常见 YOLO 数据集布局: .../images -> .../labels
            gt_labels_dir = gt_images_dir.parent / "labels"
        class_names = [s.strip() for s in args.names.split(",")] if args.names else None
        if gt_labels_dir.exists():
            print(f"GT 面板: 原图 {gt_images_dir}，标签 {gt_labels_dir}")
        else:
            print(f"[警告] GT 标签目录不存在({gt_labels_dir})，对比图将不含 GT 面板")
            gt_images_dir = None
        make_grids(model_dirs, out_root, args.grid_max_images,
                   gt_images_dir, gt_labels_dir, class_names)

    print(f"\n全部完成！各模型可视化结果位于 {out_root.resolve()} 下的对应子文件夹中。")


if __name__ == "__main__":
    main()
