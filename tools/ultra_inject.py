import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NAMES = {0: "maize", 1: "weed"}


def fit_masks(masks: torch.Tensor, hw) -> torch.Tensor:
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
    return v


def to_canvas_uint8(batch, si):
    img = batch["img"][si].detach().float().cpu().clamp(0, 1) * 255
    return img.permute(1, 2, 0).round().byte().numpy()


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
                raw = np.unpackbits(mm, axis=-1)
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
    ap.add_argument("--mode", required=True, choices=["canvas", "npz", "yolo"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights")
    ap.add_argument("--preds")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rect", default="true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--native-grid", action="store_true",
                    help="诊断用: GT 与预测都用画布全分辨率(672)算 IoU, 而非 proto 的 1/4 网格")
    args = ap.parse_args()
    args.rect = args.rect.lower() == "true"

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
