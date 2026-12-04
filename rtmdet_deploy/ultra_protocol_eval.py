"""把外部模型(RTMDet / YOLO)的预测注入 ultralytics 原生内存内 val 指标流程。

思路: 不重新实现任何指标计算, 只用 ultralytics 自己的
  SegmentationValidator._prepare_batch  -> 生成 GT(boxes 归一化*imgsz, masks 插值到 160)
  SegmentationValidator._process_batch  -> box_iou / mask_iou + match_predictions(10 个 IoU 阈值)
  SegmentMetrics.process                -> ap_per_class + best-F1 的 P/R
唯一替换的是「预测从哪来」: 外部模型在原始分辨率上预测, 再按 ratio_pad 映射回 letterbox 空间。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NAMES = {0: "maize", 1: "weed"}
MASK = 160


def fit_masks(masks: torch.Tensor, hw) -> torch.Tensor:
    """把 [N,H,W] 掩码双线性缩放为目标网格(ultralytics 的输入尺寸/4)并二值化。"""
    if masks.numel() == 0:
        return torch.zeros(0, hw[0], hw[1], dtype=torch.bool)
    if tuple(masks.shape[-2:]) != tuple(hw):
        masks = F.interpolate(masks[:, None].float(), size=tuple(hw),
                              mode="bilinear", align_corners=False)[:, 0]
    return masks > 0.5


def to_mask160(masks: torch.Tensor) -> torch.Tensor:      # npz 落盘用的固定网格
    return fit_masks(masks, (MASK, MASK))


def masks_to_canvas(masks: torch.Tensor, gain: float, padw: float, padh: float, hw) -> torch.Tensor:
    """把原图分辨率掩码按 ratio_pad 贴到 letterbox 画布, 再降到 画布/4 网格。

    ultralytics 的 GT 掩码就是在补边画布里生成的, 预测也必须落在同一坐标系,
    否则 rect=True(672 画布 / 16px 边距) 时掩码会整体错位。
    """
    H, W = hw
    if masks.numel() == 0:
        return torch.zeros(0, H // 4, W // 4, dtype=torch.bool)
    if gain != 1.0:
        nh = int(round(masks.shape[-2] * gain))
        nw = int(round(masks.shape[-1] * gain))
        masks = F.interpolate(masks[:, None].float(), size=(nh, nw),
                              mode="bilinear", align_corners=False)[:, 0]
    pw, ph = int(round(padw)), int(round(padh))
    masks = F.pad(masks, (pw, max(0, W - masks.shape[-1] - pw),
                          ph, max(0, H - masks.shape[-2] - ph)), value=0)
    masks = F.interpolate(masks[:, None].float(), size=(H // 4, W // 4),
                          mode="bilinear", align_corners=False)[:, 0]
    return masks > 0.5


def masks_to_canvas(masks: torch.Tensor, gain: float, padw: float, padh: float, hw) -> torch.Tensor:
    """把原图分辨率掩码按 ratio_pad 贴到 letterbox 画布, 再降到 画布/4 网格。

    ultralytics 的 GT 掩码就是在补边画布里生成的, 预测也必须落在同一坐标系,
    否则 rect=True(672 画布 / 16px 边距) 时掩码会整体错位。
    """
    H, W = hw
    if masks.numel() == 0:
        return torch.zeros(0, H // 4, W // 4, dtype=torch.bool)
    if gain != 1.0:
        nh = int(round(masks.shape[-2] * gain))
        nw = int(round(masks.shape[-1] * gain))
        masks = F.interpolate(masks[:, None].float(), size=(nh, nw),
                              mode="bilinear", align_corners=False)[:, 0]
    pw, ph = int(round(padw)), int(round(padh))
    masks = F.pad(masks, (pw, max(0, W - masks.shape[-1] - pw),
                          ph, max(0, H - masks.shape[-2] - ph)), value=0)
    masks = F.interpolate(masks[:, None].float(), size=(H // 4, W // 4),
                          mode="bilinear", align_corners=False)[:, 0]
    return masks > 0.5


def preds_from_yolo(weights, img_files, device=0):
    from ultralytics import YOLO
    m = YOLO(weights)
    out = {}
    for f in img_files:
        r = m.predict(str(f), imgsz=640, conf=0.001, iou=0.7, max_det=300,
                      verbose=False, device=device)[0]
        n = 0 if r.boxes is None else len(r.boxes)
        masks = r.masks.data if (r.masks is not None and n) else torch.zeros(0, 640, 640)
        out[f.name] = dict(bboxes=r.boxes.xyxy.cpu().float(), conf=r.boxes.conf.cpu().float(),
                           cls=r.boxes.cls.cpu().long(), masks=masks.cpu())
    return out


def load_preds_npz(path):
    z = np.load(path)
    out = {}
    for k in z.files:
        if not k.startswith("b:"):
            continue
        n = k[2:]
        out[n] = dict(bboxes=torch.as_tensor(z["b:" + n]).float(),
                      conf=torch.as_tensor(z["c:" + n]).float(),
                      cls=torch.as_tensor(z["l:" + n]).long(),
                      masks=torch.as_tensor(
                          np.unpackbits(z["m:" + n], axis=-1, count=640 * 640)
                          .reshape(-1, 640, 640).astype(bool)))
    return out


def preds_from_rtmdet(cfg, ckpt, img_files, npz_out=None):
    from mmdet.apis import init_detector, inference_detector
    model = init_detector(cfg, ckpt, device="cuda:0")
    # 与 ultralytics 对齐: 低阈值 + 每图上限 300
    model.test_cfg.score_thr = 0.001
    model.test_cfg.max_per_img = 300
    out = {}
    for i, f in enumerate(img_files):
        res = inference_detector(model, str(f))
        p = res.pred_instances
        masks = getattr(p.masks, "tensor", p.masks)
        out[f.name] = dict(bboxes=p.bboxes.cpu().float(), conf=p.scores.cpu().float(),
                           cls=p.labels.cpu().long(), masks=masks.cpu())
        if (i + 1) % 20 == 0:
            print("rtmdet 推理 %d/%d" % (i + 1, len(img_files)), flush=True)
    if npz_out:
        flat = {}
        for n, p in out.items():
            flat["b:" + n] = p["bboxes"].numpy()
            flat["c:" + n] = p["conf"].numpy()
            flat["l:" + n] = p["cls"].numpy()
            flat["m:" + n] = np.packbits(fit_masks(p["masks"], (640, 640)).numpy(), axis=-1)
        np.savez_compressed(npz_out, **flat)
        print("已导出 %s, 共 %d 张" % (npz_out, len(out)), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["yolo", "rtmdet", "npz"])
    ap.add_argument("--weights", help="yolo 权重")
    ap.add_argument("--config")
    ap.add_argument("--checkpoint")
    ap.add_argument("--data", required=True, help="test.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--rect", default="true")
    ap.add_argument("--preds", help="预导出的 npz(rtmdet 环境导出, 本环境仅算指标)")
    ap.add_argument("--imgdir", help="测试图目录(默认从 --data 的 val 字段取)")
    ap.add_argument("--export-only", action="store_true", help="只导出预测 npz, 不算指标")
    args = ap.parse_args()

    # ---- 第一步: 只做预测, 不碰 ultralytics(方便在 mmdet 环境里跑) ----
    if args.imgdir:
        imgdir = Path(args.imgdir)
    else:
        import yaml
        imgdir = Path(yaml.safe_load(Path(args.data).read_text())["val"])
    files = sorted(p for p in imgdir.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    raw_mask = args.kind in ("yolo", "rtmdet")   # 掩码在 640 原分辨率, 需降到 160
    if args.kind == "yolo":
        preds_all = preds_from_yolo(args.weights, files)
    elif args.kind == "npz":
        preds_all = load_preds_npz(args.preds)
    else:
        preds_all = preds_from_rtmdet(args.config, args.checkpoint, files, args.preds)
        if args.export_only:
            print("EXPORT_ONLY_DONE %s" % args.preds, flush=True)
            return

    from ultralytics.models.yolo.segment.val import SegmentationValidator

    v = SegmentationValidator(args=dict(
        model=None, data=args.data, split="val", imgsz=args.imgsz,
        conf=0.001, iou=0.7, max_det=300, task="segment", mode="val",
        batch=args.batch, workers=4, plots=False, verbose=False,
        rect=args.rect.lower() == "true",
        overlap_mask=True, save_json=False, save_txt=False, half=False,
        single_cls=False, agnostic_nms=False, compile=False, visualize=False,
    ))
    from ultralytics.data.utils import check_det_dataset
    v.data = check_det_dataset(args.data)
    v.device = torch.device("cuda:0")
    v.seen = 0
    v.stride = 32
    v.names = NAMES
    v.metrics.names = NAMES
    from ultralytics.utils import ops
    v.process = ops.process_mask   # proto 分辨率(160) 掩码, 与 save_json=False 时一致

    # 用 ultralytics 自己的 dataloader 产生 GT 与 letterbox 几何
    dl = v.get_dataloader(v.data["val"], args.batch)
    for batch in dl:
        batch = v.preprocess(batch)
        preds = []
        for si, im_file in enumerate(batch["im_file"]):
            name = Path(im_file).name
            p = preds_all[name]
            gain = float(batch["ratio_pad"][si][0][0])
            padw, padh = [float(x) for x in batch["ratio_pad"][si][1]]
            assert tuple(batch["ori_shape"][si]) == (args.imgsz, args.imgsz), \
                "本脚本假定原图为正方形(与数据集一致), 否则掩码需在 pad 画布上重排"
            bx = p["bboxes"].clone()
            bx[:, [0, 2]] = bx[:, [0, 2]] * gain + padw
            bx[:, [1, 3]] = bx[:, [1, 3]] * gain + padh
            dev = v.device
            h, w = batch["img"].shape[2:]
            preds.append({"bboxes": bx.to(dev), "conf": p["conf"].to(dev),
                          "cls": p["cls"].to(dev),
                          "masks": masks_to_canvas(p["masks"], gain, padw, padh, (h, w)).to(dev)})
        v.update_metrics(preds, batch)

    v.metrics.process()
    m_box, m_seg = v.metrics.box, v.metrics.seg
    cls_idx = getattr(m_seg, "ap_class_index", None)
    per_class = {}
    if cls_idx is not None:
        for i, c in enumerate(cls_idx):
            per_class[NAMES[int(c)]] = dict(
                P=float(m_seg.p[i]), R=float(m_seg.r[i]),
                mAP50=float(m_seg.ap50[i]), mAP50_95=float(m_seg.ap[i]))
    res = {
        "model": Path(args.out).stem,
        "n_images": v.seen,
        "box_P": float(m_box.mp), "box_R": float(m_box.mr),
        "box_mAP50": float(m_box.map50), "box_mAP50_95": float(m_box.map),
        "mask_P": float(m_seg.mp), "mask_R": float(m_seg.mr),
        "mask_mAP50": float(m_seg.map50), "mask_mAP50_95": float(m_seg.map),
        "per_class_mask": per_class,
        "protocol": "ultralytics-inmemory (SegmentationValidator + SegmentMetrics, conf=0.001, iou=0.7, max_det=300, imgsz=640)",
    }
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("RESULT %s boxAP=%.2f boxAP50=%.2f maskP=%.2f maskR=%.2f maskAP50=%.2f maskAP=%.2f weedAP=%.2f" % (
        res["model"], res["box_mAP50_95"] * 100, res["box_mAP50"] * 100,
        res["mask_P"] * 100, res["mask_R"] * 100, res["mask_mAP50"] * 100,
        res["mask_mAP50_95"] * 100, per_class.get("weed", {}).get("mAP50_95", float("nan")) * 100))


if __name__ == "__main__":
    main()
