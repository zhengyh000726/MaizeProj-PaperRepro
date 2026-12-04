"""把外部模型(RTMDet)接进 ultralytics 原生内存内 val 指标流程。

分三步, 目的是让 RTMDet 与 YOLO 模型走完全相同的输入几何与指标代码:
  --mode canvas : 用 ultralytics 自己的 dataloader 导出 letterbox 画布(RGB uint8)
  --mode rtmdet : (mmdet 环境) 在画布上推理, 输出画布坐标下的 boxes/scores/masks
  --mode npz    : (ultralytics 环境) 把预测喂回 SegmentationValidator.update_metrics
  --mode yolo   : (校验用) 直接跑模型 forward, 走同一套 postprocess/指标, 应复现 m.val()

指标部分不做任何自研: GT 由 _prepare_batch 生成, 匹配用 mask_iou/box_iou + match_predictions,
聚合用 SegmentMetrics.process(ap_per_class + best-F1)。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NAMES = {0: "maize", 1: "weed"}


def fit_masks(masks: torch.Tensor, hw) -> torch.Tensor:
    """[N,H,W] 掩码双线性缩放到目标网格并二值化。"""
    if masks.numel() == 0:
        return torch.zeros(0, hw[0], hw[1], dtype=torch.bool)
    if tuple(masks.shape[-2:]) != tuple(hw):
        down = hw[0] * hw[1] < masks.shape[-2] * masks.shape[-1]
        masks = F.interpolate(masks[:, None].float(), size=tuple(hw),
                              mode="area" if down else "bilinear",
                              align_corners=None if down else False)[:, 0]
    return masks > 0.5


def build_validator(args):
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.models.yolo.segment.val import SegmentationValidator
    from ultralytics.utils import ops

    v = SegmentationValidator(args=dict(
        model=None, data=args.data, split="val", imgsz=640, conf=0.001, iou=0.7,
        max_det=300, task="segment", mode="val", batch=args.batch, workers=4,
        plots=False, verbose=False, rect=args.rect, overlap_mask=True,
        save_json=False, save_txt=False, half=False, single_cls=False,
        agnostic_nms=False, compile=False, visualize=False,
    ))
    v.data = check_det_dataset(args.data)
    v.device = torch.device("cuda:0")
    v.seen = 0
    v.stride = 32
    v.nc = len(NAMES)
    v.end2end = False
    v.end2end = False
    v.names = NAMES
    v.metrics.names = NAMES
    v.process = ops.process_mask_native if args.native_grid else ops.process_mask
    v._grid = "672-native" if args.native_grid else "168(proto)"; v.args.native_grid = args.native_grid
    # 默认 proto 网格(画布/4)=论文口径; --native-grid 时为全分辨率诊断口径
    return v


def to_canvas_uint8(batch, si):
    """ultralytics 的 letterbox 画布(RGB uint8), 保证与 GT 同一坐标系。"""
    img = batch["img"][si].detach().float().cpu().clamp(0, 1) * 255
    return img.permute(1, 2, 0).round().byte().numpy()          # RGB, letterbox 画布


def m_export_canvas(v, out):
    dl = v.get_dataloader(v.data["val"], v.args.batch)
    arrs, names = [], []
    for batch in dl:
        batch = v.preprocess(batch)
        for si, f in enumerate(batch["im_file"]):
            arrs.append(to_canvas_uint8(batch, si))
            names.append(Path(f).name)
    np.savez_compressed(out, canvases=np.stack(arrs), names=np.array(names))
    print("CANVAS_DONE %d %s" % (len(arrs), out), flush=True)


def m_rtmdet(cfg, ckpt, canvases_npz, out):
    """在 letterbox 画布上推理(不缩放, 不做 test-time Resize), 输出画布坐标预测。"""
    from mmdet.apis import init_detector

    z = np.load(canvases_npz, allow_pickle=True)
    canvases, names = z["canvases"], [str(x) for x in z["names"]]
    model = init_detector(cfg, ckpt, device="cuda:0")
    model.test_cfg.score_thr = 0.001     # 与 ultralytics 的 conf=0.001 对齐
    model.test_cfg.max_per_img = 300

    flat = {}
    for i, (cv, nm) in enumerate(zip(canvases, names)):
        H, W = cv.shape[:2]
        from mmdet.structures import DetDataSample
        ds = DetDataSample()
        ds.set_metainfo(dict(img_id=i, img_shape=(H, W), ori_shape=(H, W),
                             pad_shape=(H, W), scale_factor=(1.0, 1.0)))
        d = dict(inputs=[torch.from_numpy(np.ascontiguousarray(cv[:, :, ::-1]))
                         .permute(2, 0, 1).float()],
                 data_samples=[ds])
        d = model.data_preprocessor(d, False)
        res = model.predict(d["inputs"], d["data_samples"], rescale=False)
        p = res[0].pred_instances
        masks = getattr(p.masks, "tensor", p.masks)
        if masks is not None and masks.numel():
            m = (masks.float().cpu() > 0.5).numpy()
        else:
            m = np.zeros((0, H, W), dtype=bool)
        flat["b:" + nm] = p.bboxes.cpu().float().numpy()
        flat["c:" + nm] = p.scores.cpu().float().numpy()
        flat["l:" + nm] = p.labels.cpu().long().numpy()
        flat["m:" + nm] = np.packbits(m, axis=-1)
        if (i + 1) % 20 == 0:
            print("rtmdet %d/%d" % (i + 1, len(names)), flush=True)
    np.savez_compressed(out, **flat)
    print("RTMDET_DONE %s" % out, flush=True)


def load_npz_preds(path):
    z = np.load(path, allow_pickle=True)
    out = {}
    for k in z.files:
        if not k.startswith("b:"):
            continue
        n = k[2:]
        out[n] = dict(bboxes=torch.as_tensor(z["b:" + n]).float(),
                      conf=torch.as_tensor(z["c:" + n]).float(),
                      cls=torch.as_tensor(z["l:" + n]).long(),
                      masks_packed=z["m:" + n])
    return out


def m_eval_with_preds(v, preds_all, out, tag):
    dl = v.get_dataloader(v.data["val"], v.args.batch)
    for batch in dl:
        batch = v.preprocess(batch)
        preds = []
        for si, f in enumerate(batch["im_file"]):
            nm = Path(f).name
            p = preds_all[nm]
            h, w = batch["img"].shape[2:]
            hw = (h // 4, w // 4)
            if "masks_packed" in p:
                mm = p["masks_packed"]
                gh, gw = hw
                raw = np.unpackbits(mm, axis=-1)      # (N, H_canvas, W_canvas) 位图
                raw = torch.as_tensor(raw.copy()).bool()
                masks = (raw if v.args.native_grid else fit_masks(raw, hw)).to(v.device)
            else:
                masks = p["masks"].to(v.device)
            preds.append({"bboxes": p["bboxes"].to(v.device), "conf": p["conf"].to(v.device),
                          "cls": p["cls"].to(v.device), "masks": masks})
        v.update_metrics(preds, batch)
    report(v, out, tag)


def m_yolo(weights, v, out):
    from ultralytics import YOLO
    model = YOLO(weights).model.to(v.device).eval()
    dl = v.get_dataloader(v.data["val"], v.args.batch)
    for batch in dl:
        batch = v.preprocess(batch)
        with torch.no_grad():
            raw = model(batch["img"])
        v.update_metrics(v.postprocess(raw), batch)
    report(v, out, "yolo-native")


def report(v, out, tag):
    v.metrics.process()
    box, seg = v.metrics.box, v.metrics.seg
    per_class = {}
    if getattr(seg, "ap_class_index", None) is not None:
        for i, c in enumerate(seg.ap_class_index):
            per_class[NAMES[int(c)]] = dict(P=float(seg.p[i]), R=float(seg.r[i]),
                                            mAP50=float(seg.ap50[i]), mAP50_95=float(seg.ap[i]))
    res = dict(model=tag, n_images=v.seen,
               box_P=float(box.mp), box_R=float(box.mr),
               box_mAP50=float(box.map50), box_mAP50_95=float(box.map),
               mask_P=float(seg.mp), mask_R=float(seg.mr),
               mask_mAP50=float(seg.map50), mask_mAP50_95=float(seg.map),
               per_class_mask=per_class,
               protocol="ultralytics SegmentationValidator+SegmentMetrics (conf=0.001, iou=0.7, max_det=300, imgsz=640, rect=%s)" % v.args.rect)
    Path(out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("RESULT %s boxP=%.2f boxR=%.2f boxAP50=%.2f boxAP=%.2f maskP=%.2f maskR=%.2f maskAP50=%.2f maskAP=%.2f weedAP50=%.2f weedAP=%.2f maizeAP=%.2f" % (
        tag, res["box_P"] * 100, res["box_R"] * 100, res["box_mAP50"] * 100, res["box_mAP50_95"] * 100,
        res["mask_P"] * 100, res["mask_R"] * 100, res["mask_mAP50"] * 100, res["mask_mAP50_95"] * 100,
        per_class.get("weed", {}).get("mAP50", float("nan")) * 100,
        per_class.get("weed", {}).get("mAP50_95", float("nan")) * 100,
        per_class.get("maize", {}).get("mAP50_95", float("nan")) * 100), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["canvas", "rtmdet", "npz", "yolo"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights")
    ap.add_argument("--config")
    ap.add_argument("--checkpoint")
    ap.add_argument("--canvases")
    ap.add_argument("--preds")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rect", default="true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--native-grid", action="store_true",
                    help="诊断用: GT 与预测都用画布全分辨率(672)算 IoU, 而非 proto 的 1/4 网格")
    args = ap.parse_args()
    args.rect = args.rect.lower() == "true"

    if args.mode == "rtmdet":
        m_rtmdet(args.config, args.checkpoint, args.canvases, args.out)
        return

    v = build_validator(args)
    tag = args.tag or Path(args.out).stem
    if args.mode == "canvas":
        m_export_canvas(v, args.out)
    elif args.mode == "yolo":
        m_yolo(args.weights, v, args.out)
    else:
        m_eval_with_preds(v, load_npz_preds(args.preds), args.out, tag)


if __name__ == "__main__":
    main()
