#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""固定 8:1:1 划分下的测试脚本：valid + test 双口径评估，并自动生成对比表。

作用
----
1. 把若干 best.pt 在 datasets/maize/{valid,test} 上各跑一遍 val（imgsz 640 / batch 16，
   与训练脚本的自评口径一致）；
2. 自动识别基线 run，算出每个模型相对基线的 Δ；
3. 输出宽表 CSV、Δ CSV、以及可直接看的 HTML 对比表（valid / test 双列 + P/R 分解）。

与 eval_on_test.py 的分工
------------------------
- eval_on_test.py：只测 test（或单个 split），偏“快速看一个数”；
- eval_811.py（本脚本）：valid + test 一起测，带基线与 Δ，偏“出对比表”。

用法示例
--------
# 1) 默认：评估 runs/maize811 下全部 run，只测 test（--device 默认 6）
python train_code/eval_811.py

# 2) 指定权重 / 同时测 valid 与 test / 指定设备
python train_code/eval_811.py --splits valid,test --device 0
python train_code/eval_811.py --weights runs/maize811/baseline_811_s42 runs/maize811/C2PSCA_811_s42

# 3) 换划分（例如 5 折的某个折目录）也通用
python train_code/eval_811.py --data-root datasets/maize --splits valid,test --out runs/test_eval/my811

输出（默认 runs/test_eval/811/）
    eval_summary.csv   每个 run 一行：参数量、轮数、各 split 的 box/mask × all/maize/weed × P R mAP50 mAP50-95
    eval_delta.csv     上述指标相对基线的 Δ（百分比点）
    eval_table.html    主表（valid/test 双口径）+ 逐类明细（all/maize/weed）+ test 上的 P/R 分解
    runs/<split>/<run>/  ultralytics 原生的 val 明细

终端输出同样给逐类明细：每个 split 一张表，每个 run 三行（all / maize / weed），
列为 Box 与 Mask 的 P、R、mAP50、mAP50-95（YOLO 官方 val 默认只在 verbose 且非训练时逐类打印）。
"""

import argparse
import csv
import json
import sys
from glob import glob
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from ultralytics import YOLO  # noqa: E402

TASKS = ("box", "mask")           # mask 对应 result.seg
CLASSES = ("all", "maize", "weed")
METRICS = ("P", "R", "mAP50", "mAP50-95")

# HTML 主表展示的指标（键为 f"{task}_{cls}_{metric}"）
TABLE_KEYS = [
    ("mask_all_mAP50-95", "Mask all 50-95"),
    ("mask_all_mAP50", "Mask all m50"),
    ("box_all_mAP50-95", "Box all 50-95"),
    ("mask_maize_mAP50-95", "Mask maize 50-95"),
    ("mask_weed_mAP50-95", "Mask weed 50-95"),
    ("mask_weed_mAP50", "Mask weed m50"),
]
# HTML P/R 分解表（只用 test）
PR_KEYS = [
    ("mask_all_P", "Mask all P"),
    ("mask_all_R", "Mask all R"),
    ("mask_weed_P", "Mask weed P"),
    ("mask_weed_R", "Mask weed R"),
]


def parse_args():
    p = argparse.ArgumentParser(
        description="8:1:1 划分：valid + test 双口径评估并生成对比表",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--weights", nargs="+", default=[str(PROJECT / "runs/maize811/*")],
                   help="权重路径 / run 目录 / 通配符，可给多个")
    p.add_argument("--data-root", default=str(PROJECT / "datasets/maize"),
                   help="数据集根目录（其下有 valid/images、test/images）")
    p.add_argument("--splits", default="test",
                   help="要评估的子集，逗号分隔，可选 valid,test")
    p.add_argument("--baseline", default="",
                   help="基线 run 名（子串匹配）；留空则自动找含 baseline 的 run")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="6")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--conf", type=float, default=0.001, help="算 mAP 时保持 0.001")
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--names", default="maize,weed", help="类别名，逗号分隔")
    p.add_argument("--out", default=str(PROJECT / "runs/test_eval/811"))
    p.add_argument("--plots", action="store_true", help="保存 PR 曲线、混淆矩阵等")
    p.add_argument("--quiet", action="store_true", help="不在终端打印完整表格")
    return p.parse_args()


# ---------------------------------------------------------------- 权重解析
def resolve_weights(raw):
    """把 '目录 / 通配符 / .pt 文件' 统一展开成 best.pt 列表。"""
    found = []
    for item in raw:
        s = str(item)
        if any(ch in s for ch in "*?["):
            hits = sorted(glob(s))
            if not hits:
                print(f"[warn] 通配符无匹配：{s}")
            for h in hits:
                found.extend(resolve_weights([h]))
            continue
        p = Path(s)
        if not p.is_absolute():
            p = PROJECT / p
        p = p.resolve()
        if p.is_dir():
            cand = p / "weights" / "best.pt"
            if cand.exists():
                found.append(cand)
            else:
                found.extend(sorted(p.glob("*/weights/best.pt")))
        elif p.is_file():
            if p.suffix.lower() == ".pt":
                found.append(p)
        else:
            print(f"[warn] 路径不存在：{p}")
    seen, out = set(), []
    for p in found:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def run_name_of(wp):
    """runs/maize811/xxx/weights/best.pt -> xxx"""
    # 历史 run 目录：runs/.../<run>/weights/best.pt -> <run>
    # 随论文发布的命名权重：weights/<model>_811_s42.pt -> <model>_811_s42
    if wp.name == "best.pt" and wp.parent.name == "weights":
        return wp.parent.parent.name
    return wp.stem


def trained_epochs(wp):
    """读同目录 results.csv 最后一行 epoch；读不到返回 None。"""
    f = wp.parent.parent / "results.csv"
    if not f.exists():
        return None
    try:
        lines = [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return int(float(lines[-1].split(",")[0])) if len(lines) > 1 else None
    except Exception:
        return None


# ---------------------------------------------------------------- 数据准备
def list_images(img_dir):
    if not img_dir.is_dir():
        raise SystemExit(f"找不到图像目录：{img_dir}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    return sorted(p for p in img_dir.iterdir() if p.suffix.lower() in exts)


def write_yaml(img_dir, names, dst):
    """val 直接指向图像目录（绝对路径），ultralytics 会按 ../labels 自动配对标注。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(
        f"path: {img_dir.parent.as_posix()}\n"
        f"train: {img_dir.as_posix()}\n"
        f"val: {img_dir.as_posix()}\n"
        f"nc: {len(names)}\n"
        f"names: {names}\n",
        encoding="utf-8",
    )
    return dst


# ---------------------------------------------------------------- 指标抽取
def extract(result):
    rec = {}
    for task in TASKS:
        obj = getattr(result, "seg" if task == "mask" else "box", None)
        if obj is None:
            continue
        rec[task] = {"all": {"P": float(obj.mp), "R": float(obj.mr),
                             "mAP50": float(obj.map50), "mAP50-95": float(obj.map)}}
        for i, cname in enumerate(result.names.values()):
            rec[task][cname] = {"P": float(obj.p[i]), "R": float(obj.r[i]),
                                "mAP50": float(obj.ap50[i]),
                                "mAP50-95": float(obj.ap[i].mean())}
    return rec


def evaluate(model, yaml_file, split, out_dir, run, args):
    kw = dict(data=str(yaml_file), split="val", imgsz=args.imgsz, batch=args.batch,
              workers=args.workers, conf=args.conf, iou=args.iou,
              plots=args.plots, verbose=False,
              project=str(out_dir / "runs" / split), name=run, exist_ok=True)
    try:
        return model.val(device=args.device, **kw)
    except (NotImplementedError, RuntimeError) as e:
        # 本地 torchvision 缺 CUDA nms 时的回退
        if args.device == "cpu":
            raise
        print(f"[warn] device={args.device} 不可用（{type(e).__name__}），改用 CPU 重跑")
        return model.val(device="cpu", **kw)


# ---------------------------------------------------------------- 表格渲染
def cls_of(d, eps=0.05):
    if d is None or abs(d) <= eps:
        return "flat"
    return "up" if d > 0 else "down"


def num_cell(v, d=None):
    if v is None:
        return "—"
    s = f"{v:.2f}"
    if d is None:
        return s
    return f"{s}<span class='dl {cls_of(d)}'>{'+' if d > 0 else ''}{d:.2f}</span>"


def render_html(rows, splits, base_run, args, n_img, out_path):
    body = []
    for r in rows:
        cells = []
        for sp in splits:
            for key, _ in TABLE_KEYS:
                v = r.get(f"{sp}_{key}")
                d = None if base_run is None or r["run"] == base_run else r.get(f"{sp}_d_{key}")
                cells.append(f"<td class='num'>{num_cell(v, d)}</td>")
        tr_cls = "base" if r["run"] == base_run else ""
        body.append(
            f"<tr class='{tr_cls}'><td class='model'>{r.get('label', r['run'])}</td>"
            f"<td class='sub'>{r['params_M']:.3f}M<br><span class='dp'>{r.get('delta_params', '')}</span></td>"
            f"<td class='num'>{r['epochs'] if r['epochs'] is not None else '—'}</td>"
            f"{''.join(cells)}</tr>")

    head_groups = "".join(
        f"<th colspan='{len(TABLE_KEYS)}' class='grp'>{sp}（{n_img.get(sp, '?')} 张）</th>"
        for sp in splits)
    head_sub = "".join(
        "".join(f"<th>{lab}<br><span class='sub2'>{sp}</span></th>" for _, lab in TABLE_KEYS)
        for sp in splits)

    pr_rows = []
    if "test" in splits:
        for r in rows:
            def pc(key):
                v = r.get(f"test_{key}")
                d = None if base_run is None or r["run"] == base_run else r.get(f"test_d_{key}")
                if v is None:
                    return "<td class='num'>—</td>"
                if d is None:
                    return f"<td class='num'>{v:.2f}</td>"
                return (f"<td class='num'>{v:.2f}"
                        f"<span class='dl {cls_of(d)}'>{'+' if d > 0 else ''}{d:.2f}</span></td>")
            pr_rows.append(
                f"<tr><td class='model'>{r.get('label', r['run'])}</td>"
                + "".join(pc(k) for k, _ in PR_KEYS) + "</tr>")

    pr_block = ""
    if pr_rows:
        pr_block = (
            "<h2>P / R 分解（test）——看模块把工作点往哪边推</h2>"
            "<table><thead><tr><th>模型</th>"
            + "".join(f"<th>{lab}</th>" for _, lab in PR_KEYS)
            + "</tr></thead><tbody>" + "".join(pr_rows) + "</tbody></table>")

    # 逐类明细（每个 split：模型 × all/maize/weed × box/mask × P R mAP50 mAP50-95）
    PC_TASKS = [("box", "BoxP", "P"), ("box", "BoxR", "R"),
                ("box", "Box50", "mAP50"), ("box", "Box95", "mAP50-95"),
                ("mask", "MskP", "P"), ("mask", "MskR", "R"),
                ("mask", "Msk50", "mAP50"), ("mask", "Msk95", "mAP50-95")]
    pc_blocks = []
    for sp in splits:
        trs = []
        for r in rows:
            for j, cls in enumerate(CLASSES):
                cells = []
                for task, _, mk in PC_TASKS:
                    v = r.get(f"{sp}_{task}_{cls}_{mk}")
                    d = None if (base_run is None or r["run"] == base_run) \
                        else r.get(f"{sp}_d_{task}_{cls}_{mk}")
                    cells.append(f"<td class='num'>{num_cell(v, d)}</td>")
                trs.append(
                    f"<tr class='{'base' if r['run'] == base_run else ''}"
                    f"{' grpstart' if j == 0 else ''}'>"
                    + (f"<td class='model' rowspan='{len(CLASSES)}'>"
                       f"{r.get('label', r['run'])}</td>" if j == 0 else "")
                    + f"<td class='sub'>{cls}</td>{''.join(cells)}</tr>")
        pc_blocks.append(
            f"<h2>{sp} · 逐类明细（{n_img.get(sp, '?')} 张）</h2>"
            "<table><thead><tr><th>模型</th><th>类别</th>"
            + "".join(f"<th>{lab}</th>" for _, lab, _ in PC_TASKS)
            + "</tr></thead><tbody>" + "".join(trs) + "</tbody></table>")
    pc_block = "".join(pc_blocks)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>8:1:1 划分 · 模块有效性对比</title>
<style>
  :root {{ --line:#e3e6ec; --ink:#1c2430; --muted:#6b7684; --up:#1f9d55; --down:#d64545; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:#f5f6f8; color:var(--ink);
         font:14px/1.55 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif; }}
  .wrap {{ max-width:1460px; margin:0 auto; background:#fff; border:1px solid var(--line);
          border-radius:10px; padding:26px 28px 22px; }}
  h1 {{ font-size:19px; margin:0 0 4px; letter-spacing:.2px; }}
  h2 {{ font-size:15px; margin:26px 0 10px; padding-left:9px; border-left:3px solid #3b6fd4; }}
  .meta {{ color:var(--muted); font-size:12.5px; margin-bottom:18px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th,td {{ border:1px solid var(--line); padding:7px 9px; text-align:center; }}
  thead th {{ background:#f0f3f8; font-weight:600; }}
  th.grp {{ background:#e4eaf6; }}
  .sub2 {{ font-weight:400; color:var(--muted); font-size:11px; }}
  td.model {{ text-align:left; font-weight:600; white-space:nowrap; }}
  td.sub {{ color:var(--muted); font-size:11.5px; }}
  .dp {{ font-size:10.5px; }}
  td.num {{ font-variant-numeric:tabular-nums; }}
  tr.base td {{ background:#fafbfd; }}
  tr.grpstart td {{ border-top:2px solid #cdd5e4; }}
  tr.base.grpstart td {{ border-top:2px solid #b9c6dd; }}
  .dl {{ display:block; font-size:11px; margin-top:1px; }}
  .dl.up {{ color:var(--up); }} .dl.down {{ color:var(--down); }} .dl.flat {{ color:var(--muted); }}
  .legend {{ margin-top:16px; padding-top:14px; border-top:1px dashed var(--line);
            color:var(--muted); font-size:12px; line-height:1.7; }}
  .legend b {{ color:var(--ink); }}
  .warn {{ margin-top:12px; padding:10px 12px; background:#fff8e9; border:1px solid #f0dcae;
          border-radius:8px; font-size:12.5px; color:#7a5b12; }}
  code {{ background:#f2f4f8; padding:1px 4px; border-radius:3px; font-size:12px; }}
</style></head><body><div class="wrap">
<h1>YOLO26n-seg 与缝合模块 · 固定 8:1:1 划分对比</h1>
<div class="meta">数据：{Path(args.data_root).name}（train / valid / test 三者互斥）·
imgsz {args.imgsz} · batch {args.batch} · 指标由各 run 的 best.pt 重评得到 ·
基线：{base_run or "未识别"}</div>

<h2>主表：{' 与 '.join(splits)}{' 双口径' if len(splits) > 1 else ''}</h2>
<table><thead><tr><th rowspan="2">模型</th><th rowspan="2">参数量</th><th rowspan="2">轮数</th>
{head_groups}</tr><tr>{head_sub}</tr></thead><tbody>{''.join(body)}</tbody></table>

{pc_block}

{pr_block}

<div class="legend">
  <b>读法：</b>每格第一行为绝对值，第二行为 Δ（相对基线，绿色=提升、红色=下降）。<br>
  <b>test 独立性：</b>固定划分下 test 从未参与训练，数值可直接对外报告。<br>
  <b>轮数：</b>若各 run 轮数差异较大（尤其早停时间差 200 轮以上），训练长度本身就是混杂因素，
  判读差异时要一并考虑。
</div>
<div class="warn">
  <b>提醒：</b>单 seed 单划分下，各模型只有 1 个数、没有 ±std。经验上同参数重训的波动可达 ±0.6pt，
  因此 <b>Δ 在 0.6pt 以内的排序不应下结论</b>；要定论请补 seed1/seed2 或改用多折。
</div>
</div></body></html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


# ---------------------------------------------------------------- 主流程
def main():
    args = parse_args()
    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = PROJECT / data_root
    data_root = data_root.resolve()
    names = [s.strip() for s in args.names.split(",") if s.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT / out_dir
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 每个 split 建一份临时 data yaml（绝对路径，避免相对路径拼接问题）
    yamls, n_img = {}, {}
    for sp in splits:
        img_dir = data_root / sp / "images"
        n_img[sp] = len(list_images(img_dir))
        yamls[sp] = write_yaml(img_dir, names, out_dir / "data" / f"{sp}.yaml")
        print(f"[data] {sp:5s} {n_img[sp]:3d} 张  {img_dir}")

    weights = resolve_weights(args.weights)
    if not weights:
        raise SystemExit("没有解析到任何权重，检查 --weights")
    print(f"[eval] 待评估权重 {len(weights)} 个，splits={splits}\n")

    rows = []
    for i, wp in enumerate(weights, 1):
        run = run_name_of(wp)
        print(f"[{i}/{len(weights)}] {run}")
        model = YOLO(str(wp))
        # 参数量统一按 fused（推理部署态）口径：BN 折叠进卷积、移除 end2end 训练分支
        # 与训练专用 proto 层。这与服务器 val 终端打印的 "summary (fused)" 一致，
        # 也与官方 model card 口径一致。在 deepcopy 上 fuse，不影响本模型后续 val。
        import copy

        try:
            n_params = sum(p.numel() for p in copy.deepcopy(model.model).fuse().parameters()) / 1e6
        except Exception:
            n_params = sum(p.numel() for p in model.model.parameters()) / 1e6
        r = {"run": run, "weight": str(wp),
             "params_M": round(n_params, 3),
             "epochs": trained_epochs(wp)}
        for sp in splits:
            result = evaluate(model, yamls[sp], sp, out_dir, run, args)
            rec = extract(result)
            for task in TASKS:
                for cls in CLASSES:
                    d = rec.get(task, {}).get(cls)
                    if not d:
                        continue
                    for mk in METRICS:
                        r[f"{sp}_{task}_{cls}_{mk}"] = round(d[mk] * 100, 2)
            print(f"    {sp:5s} mask50-95 all={r.get(f'{sp}_mask_all_mAP50-95', float('nan')):6.2f}"
                  f" maize={r.get(f'{sp}_mask_maize_mAP50-95', float('nan')):6.2f}"
                  f" weed={r.get(f'{sp}_mask_weed_mAP50-95', float('nan')):6.2f}"
                  f" | box50-95 all={r.get(f'{sp}_box_all_mAP50-95', float('nan')):6.2f}"
                  f" maize={r.get(f'{sp}_box_maize_mAP50-95', float('nan')):6.2f}"
                  f" weed={r.get(f'{sp}_box_weed_mAP50-95', float('nan')):6.2f}")
        rows.append(r)

    # ---------------- 基线识别与 Δ ----------------
    base_run = None
    if args.baseline:
        hit = [x["run"] for x in rows if args.baseline.lower() in x["run"].lower()]
        if hit:
            base_run = hit[0]
        else:
            print(f"[warn] --baseline {args.baseline} 没匹配到任何 run，跳过 Δ")
    else:
        hit = [x["run"] for x in rows if "baseline" in x["run"].lower()]
        base_run = hit[0] if hit else None
    if base_run:
        print(f"\n[base] 基线 = {base_run}")
    else:
        print("\n[warn] 未识别到基线 run，所有 Δ 列将留空（可用 --baseline 指定）")

    base = next((x for x in rows if x["run"] == base_run), None)
    for r in rows:
        if base is None:
            continue
        for sp in splits:
            for task in TASKS:
                for cls in CLASSES:
                    for mk in METRICS:
                        k = f"{sp}_{task}_{cls}_{mk}"
                        if k in r and k in base:
                            r[f"{sp}_d_{k[len(sp) + 1:]}"] = round(r[k] - base[k], 2)
        r["delta_params"] = ("—" if base is None else
                             f"{r['params_M'] - base['params_M']:+.3f}M")

    # 显示名：去掉 _811_s42 之类的后缀，并统一历史 run 名与随论文发布权重名的显示口径
    display_rename = {
        "LSKA": "PGSA-SPPF",
        "LSKAwithC2PSCA": "PGSA-SPPF+C2PSCA",
        "LSKA+C2PSCA": "PGSA-SPPF+C2PSCA",
        "YOLO26n-seg_baseline": "YOLO26n-seg (Baseline)",
        "YOLO26n-seg_PGSA-SPPF": "+PGSA-SPPF",
        "YOLO26n-seg_C2PSCA": "+C2PSCA",
        "YOLO26n-seg_Ours_PGSA-SPPF_C2PSCA": "Ours (PGSA-SPPF+C2PSCA)",
        "YOLOv8n-seg": "YOLOv8n-seg",
        "YOLO11n-seg": "YOLO11n-seg",
    }
    for r in rows:
        name = r["run"]
        for suf in ("_811_s42", "_811", "_s42", "_s0"):
            if name.endswith(suf):
                name = name[: -len(suf)]
                break
        r["label"] = display_rename.get(name, name)
    # 基线排第一，其余按名字排序，便于逐类阅读
    if base_run:
        rows.sort(key=lambda r: (0 if r["run"] == base_run else 1, r["label"]))

    # ---------------- 终端输出 ----------------
    if not args.quiet:
        def fmt(v, w=9):
            return f"{v:>{w}.2f}" if isinstance(v, (int, float)) else f"{'-':>{w}s}"

        # 列定义：box / mask × P R mAP50 mAP50-95
        PC_COLS = [("box", "BoxP"), ("box", "BoxR"), ("box", "Box50"), ("box", "Box95"),
                   ("mask", "MskP"), ("mask", "MskR"), ("mask", "Msk50"), ("mask", "Msk95")]
        MK_OF = {"BoxP": "P", "BoxR": "R", "Box50": "mAP50", "Box95": "mAP50-95",
                 "MskP": "P", "MskR": "R", "Msk50": "mAP50", "Msk95": "mAP50-95"}

        def show_per_class(sp):
            w_run, w_cls, w_col = 27, 7, 9
            total = w_run + w_cls + w_col * len(PC_COLS)
            print(f"\n【{sp} · 逐类明细】（{n_img.get(sp, '?')} 张）")
            print("=" * total)
            print(f"{'run':{w_run}s}{'class':{w_cls}s}"
                  + "".join(f"{t:>{w_col}s}" for _, t in PC_COLS))
            print("-" * total)
            for r in rows:
                for j, cls in enumerate(CLASSES):
                    tag = r["run"][:w_run - 1] if j == 0 else ""
                    line = f"{tag:{w_run}s}{cls:{w_cls}s}"
                    for task, t in PC_COLS:
                        line += fmt(r.get(f"{sp}_{task}_{cls}_{MK_OF[t]}"), w_col)
                    print(line)
                if r is not rows[-1]:
                    print("-" * total)
            print("=" * total)
            print("注：Box=检测框，Msk=掩膜（分割）；50=mAP50，95=mAP50-95。")

        for sp in splits:
            show_per_class(sp)

        if base is not None:
            cl = ("all", "maize", "weed")
            head = f"{'run':27s}" + "".join(f"{'Δ' + sp + ' ' + c:>14s}"
                                            for c in cl for sp in splits)
            print("\n【mask mAP50-95 的 Δ vs 基线（正=更好）】")
            print(head)
            print("-" * len(head))
            for r in rows:
                line = f"{r['run'][:26]:27s}"
                for c in cl:
                    for sp in splits:
                        d = r.get(f"{sp}_d_mask_{c}_mAP50-95")
                        line += f"{d:>+14.2f}" if isinstance(d, (int, float)) else f"{'-':>14s}"
                print(line)

        eps = [r["epochs"] for r in rows if isinstance(r["epochs"], int)]
        if eps and max(eps) - min(eps) > 100:
            print(f"\n[warn] 各 run 训练轮数差异较大（{min(eps)} ~ {max(eps)} 轮），"
                  f"训练长度是混杂因素，判读差异时请注意")

    # ---------------- 落盘 ----------------
    field_order = ["run", "label", "params_M", "delta_params", "epochs", "weight"]
    summary_fields = [k for k in field_order if k in rows[0]]
    for sp in splits:
        summary_fields += [k for k in rows[0] if k.startswith(f"{sp}_") and "_d_" not in k]
    csv_path = out_dir / "eval_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    delta_fields = ["run", "label", "params_M", "delta_params", "epochs"]
    for sp in splits:
        delta_fields += [k for k in rows[0] if k.startswith(f"{sp}_d_")]
    delta_path = out_dir / "eval_delta.csv"
    with open(delta_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=delta_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    html_path = render_html(rows, splits, base_run, args, n_img, out_dir / "eval_table.html")

    json_path = out_dir / "eval.json"
    json_path.write_text(json.dumps(
        {"args": vars(args), "splits": splits, "n_images": n_img,
         "baseline": base_run, "rows": rows}, indent=1, ensure_ascii=False),
        encoding="utf-8")

    print(f"\n[out] {csv_path}")
    print(f"[out] {delta_path}")
    print(f"[out] {html_path}")
    print(f"[out] {json_path}")


if __name__ == "__main__":
    main()
