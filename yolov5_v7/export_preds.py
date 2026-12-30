# -*- coding: utf-8 -*-
"""把 YOLOv5 v7.0 的 seg 权重在 ultralytics 画布上推理，导出 ultra_inject 可用的 npz。

与 rtmdet_deploy/ultra_inject.py 的 --mode rtmdet 输出格式完全一致：
  b:<name> (N,4) xyxy 画布坐标, c:<name> (N,) conf, l:<name> (N,) cls,
  m:<name> np.packbits(mask_bool(N,H,W), axis=-1)
随后用 ultra_inject.py --mode npz 在同一 SegmentationValidator 指标链上评估，
保证 v5 与其它 6 个模型的指标口径一致。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models.common import DetectMultiBackend  # noqa: E402
from utils.augmentations import letterbox  # noqa: E402
from utils.general import check_img_size, non_max_suppression  # noqa: E402
from utils.segment.general import process_mask  # noqa: E402
from utils.torch_utils import select_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--canvases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=672)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="仅处理前 N 张(调试用)")
    args = ap.parse_args()

    device = select_device("0", batch_size=1)
    model = DetectMultiBackend(args.weights, device=device, dnn=False, data=None, fp16=False)
    stride = int(model.stride)
    imgsz = check_img_size(args.imgsz, s=stride)
    inner = model.model
    inner = inner.model if hasattr(inner, "model") else inner  # DetectMultiBackend -> SegmentationModel -> Sequential
    nm = inner[-1].nm
    print(f"model stride={stride} nm={nm} imgsz={imgsz} nc={inner[-1].nc}", flush=True)

    z = np.load(args.canvases, allow_pickle=True)
    canvases, names = z["canvases"], [str(x) for x in z["names"]]
    if args.limit:
        canvases, names = canvases[:args.limit], names[:args.limit]
    flat = {}
    for i, (cv, name) in enumerate(zip(canvases, names)):
        H, W = cv.shape[:2]
        # 画布是 ultralytics letterbox 后的 RGB uint8；v5 用 BGR + letterbox(auto=False)
        im0 = cv[:, :, ::-1].copy()
        im = letterbox(im0, imgsz, stride=stride, auto=False)[0]
        assert im.shape[:2] == (H, W), f"画布被意外缩放 {im.shape[:2]} vs {(H, W)}"
        im = np.ascontiguousarray(im.transpose((2, 0, 1))[::-1])
        x = torch.from_numpy(im).to(device).float().div(255.0)[None]
        with torch.no_grad():
            pred, proto = model(x, augment=False)[:2]
        det = non_max_suppression(pred, args.conf, args.iou, labels=[],
                                  multi_label=True, agnostic=False,
                                  max_det=args.max_det, nm=nm)[0]
        if det is None or len(det) == 0:
            m = np.zeros((0, H, W), dtype=bool)
            flat["b:" + name] = np.zeros((0, 4), np.float32)
            flat["c:" + name] = np.zeros((0,), np.float32)
            flat["l:" + name] = np.zeros((0,), np.int64)
        else:
            masks = process_mask(proto[0], det[:, 6:], det[:, :4], shape=x.shape[2:])
            m = masks.gt(0.5).cpu().numpy()
            flat["b:" + name] = det[:, :4].cpu().numpy().astype(np.float32)
            flat["c:" + name] = det[:, 4].cpu().numpy().astype(np.float32)
            flat["l:" + name] = det[:, 5].cpu().long().numpy()
        flat["m:" + name] = np.packbits(m, axis=-1)
        if (i + 1) % 20 == 0:
            print(f"v5 {i+1}/{len(names)}", flush=True)
    np.savez_compressed(args.out, **flat)
    print(f"V5_DONE {args.out} images={len(names)}", flush=True)


if __name__ == "__main__":
    main()
