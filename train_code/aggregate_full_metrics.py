# -*- coding: utf-8 -*-
"""整合 5 模型 x 3 种子 x (box/mask) x (all/maize/weed) 的 mean±std 表。

数据来源 (均为已完成的同口径评估产物, 本脚本只读):
  - runs/test_eval/seeds_3seed/eval.json            12 个 YOLO 权重 (v8n/11n/baseline/Ours), eval_811.py
  - runs/test_eval/new_models/eval.json             3 个 YOLOv12n-seg 权重, 同一 eval_811.py
  - rtmdet_deploy/repro/s{42,0,1}/perclass_s*.json  3 个 RTMDet 种子, 同一 SegmentationValidator 链补算
  - rtmdet_deploy/repro/v5_perclass_s*.json         3 个 YOLOv5n-seg 种子, 官方 v7.0 权重 + 同一注入指标链
F1 = 2PR/(P+R); std 为样本标准差 (ddof=1), n=3 (seed 42/0/1), 同一固定 8:1:1 划分。
输出: full_metrics_mean_std.csv / .json / .html (6 张表) 到 OUT_DIR。
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs/test_eval/seeds_3seed"
EVAL_JSON = OUT_DIR / "eval.json"
RT_DIR = ROOT / "rtmdet_deploy/repro"

MODELS = [
    ("RTMDet-Ins-Tiny", None),
    ("YOLOv5n-seg", None),
    ("YOLOv8n-seg", "yolov8n-seg_811_s%s"),
    ("YOLO11n-seg", "yolo11n-seg_811_s%s"),
    ("YOLOv12n-seg", "yolo12n-seg_811_s%s"),
    ("YOLO26n-seg (baseline)", "baseline_811_s%s"),
    ("DAFE-YOLO (Ours)", "LSKAwithC2PSCA_811_s%s"),
]
SEEDS = ["42", "0", "1"]
TASKS = [("box", "Box"), ("mask", "Mask")]
SCOPES = [("all", "All classes"), ("maize", "Maize"), ("weed", "Weed")]
METRICS = ["P", "R", "F1", "AP50", "AP50-95"]
FIELD = {"P": "P", "R": "R", "AP50": "mAP50", "AP50-95": "mAP50-95"}
FIELD_RT = {"P": "P", "R": "R", "AP50": "mAP50", "AP50-95": "mAP50_95"}


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def load_data():
    rows = {}
    for p in (EVAL_JSON, ROOT / "runs/test_eval/new_models/eval.json"):
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            for r in d["rows"]:
                rows[r["run"]] = r
    rt, v5 = {}, {}
    for s in SEEDS:
        rt[s] = json.loads((RT_DIR / ("s%s" % s) / ("perclass_s%s.json" % s)).read_text(encoding="utf-8"))
        vp = RT_DIR / ("v5_perclass_s%s.json" % s)
        v5[s] = json.loads(vp.read_text(encoding="utf-8")) if vp.exists() else None
    return rows, rt, v5


def value(rows, rt, v5, model, seed, task, scope, metric):
    """返回百分数数值。"""
    if model in ("RTMDet-Ins-Tiny", "YOLOv5n-seg"):
        j = (rt if model == "RTMDet-Ins-Tiny" else v5)[seed]
        if j is None:
            raise SystemExit("缺少 %s 的 seed=%s 评估结果，无法生成完整表格" % (model, seed))
        src = j["%s_all" % task] if scope == "all" else j["per_class_%s" % task][scope]
        if metric == "F1":
            return f1(src["P"], src["R"]) * 100
        return src[FIELD_RT[metric]] * 100
    tpl = MODELS[[m[0] for m in MODELS].index(model)][1]
    run = tpl % seed
    r = rows[run]
    pre = "test_%s_%s_" % (task, scope)
    if metric == "F1":
        return f1(r[pre + "P"], r[pre + "R"])
    return r[pre + FIELD[metric]]


def build():
    rows, rt, v5 = load_data()
    out = []
    for task, tlabel in TASKS:
        for scope, slabel in SCOPES:
            for model, _ in MODELS:
                for metric in METRICS:
                    v = [value(rows, rt, v5, model, s, task, scope, metric) for s in SEEDS]
                    mean, std = st.mean(v), st.stdev(v)
                    out.append(dict(task=task, task_label=tlabel, scope=scope,
                                    scope_label=slabel, model=model, metric=metric,
                                    s42=round(v[0], 4), s0=round(v[1], 4), s1=round(v[2], 4),
                                    mean=round(mean, 4), std=round(std, 4), n=3,
                                    mean_pm_std="%.2f ± %.2f" % (mean, std)))
    return out


def write_csv(records, suffix=""):
    p = OUT_DIR / ("full_metrics_mean_std%s.csv" % suffix)
    cols = ["task", "scope", "model", "metric", "s42", "s0", "s1", "mean", "std", "n", "mean_pm_std"]
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)
    return p


def write_json(records, suffix="", excluded=()):
    p = OUT_DIR / ("full_metrics_mean_std%s.json" % suffix)
    p.write_text(json.dumps(dict(
        description="7 models x 3 seeds (42/0/1) x box/mask x all/maize/weed, mean ± std (%), n=3".replace(
            "7 models", "%d models" % len(MODELS)),
        excluded=list(excluded),
        protocol="ultralytics SegmentationValidator + SegmentMetrics (conf=0.001, iou=0.7, max_det=300, imgsz=640, rect=True); F1=2PR/(P+R); std ddof=1; same fixed 8:1:1 split; YOLOv5n-seg trained with official YOLOv5 v7.0 chain (AdamW/cos_lr/400e) and evaluated through the same injection metrics chain",
        sources=["runs/test_eval/seeds_3seed/eval.json", "runs/test_eval/new_models/eval.json",
                 "rtmdet_deploy/repro/s{42,0,1}/perclass_s*.json", "rtmdet_deploy/repro/v5_perclass_s*.json"],
        records=records), indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def cell(rec, maxmean):
    cls = ' class="best"' if abs(rec["mean"] - maxmean) < 1e-9 else ""
    return '<td%s>%s</td>' % (cls, rec["mean_pm_std"])


def write_html(records, suffix="", excluded=()):
    idx = {(r["task"], r["scope"], r["model"], r["metric"]): r for r in records}
    parts = []
    parts.append("""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>Box / Mask 指标整合表 (mean ± std, n=3)</title>
<style>
body{font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif;margin:28px;color:#1f2328;background:#fff}
h1{font-size:20px;margin:0 0 6px}h2{font-size:16px;margin:26px 0 8px;padding-bottom:5px;border-bottom:2px solid #d0d7de}
.note{font-size:12.5px;color:#57606a;line-height:1.7;margin-bottom:18px;background:#f6f8fa;padding:10px 14px;border-left:3px solid #0969da}
table{border-collapse:collapse;font-size:13px;margin-bottom:6px;width:100%;max-width:1050px}
th,td{border:1px solid #d0d7de;padding:6px 10px;text-align:center}
th{background:#f6f8fa;font-weight:600}td:first-child,th:first-child{text-align:left}
tr.ours td{background:#f0f7ff}td.best{font-weight:700;color:#0969da}
caption{caption-side:top;text-align:left;font-size:13px;font-weight:600;padding:6px 0;color:#24292f}
</style></head><body>""")
    parts.append("<h1>Box / Mask 指标整合表 — mean ± std (n = 3)</h1>")
    note = """<div class="note">
7 个模型 × 3 个随机种子（42 / 0 / 1）× Box/Mask × all/maize/weed，单位 %。<br>
口径：ultralytics SegmentationValidator + SegmentMetrics（conf=0.001, iou=0.7, max_det=300, imgsz=640, rect=True）；F1 = 2PR/(P+R)；std 为跨种子样本标准差（ddof=1），不是跨折；全部在同一固定 8:1:1 划分的测试集（89 张）上评估。<br>
YOLOv12n-seg 用官方 8.4.26 结构 yaml + 上游 seg release 权重；YOLOv5n-seg 因官方 v7.0 权重与 Ultralytics 8.x 不前向兼容，采用官方 YOLOv5 v7.0 训练链（400e / batch64 / imgsz640 / AdamW / cos_lr / 固定划分），预测经同一画布注入链接入上述指标口径。<br>
蓝色加粗 = 该列均值最高；浅蓝行 = DAFE-YOLO (Ours)。all 为两类 macro 平均，maize / weed 为逐类指标。
</div>"""
    note = note.replace("7 个模型", "%d 个模型" % len(MODELS))
    if excluded:
        note = note.replace("蓝色加粗", "本版剔除：%s。<br>蓝色加粗" % "、".join(excluded))
    parts.append(note)
    for task, tlabel in TASKS:
        parts.append("<h2>%s 指标</h2>" % tlabel)
        for scope, slabel in SCOPES:
            parts.append('<table><caption>Table %s — %s %s</caption>' % (
                {"box": "B", "mask": "M"}[task] + {"all": "1", "maize": "2", "weed": "3"}[scope],
                tlabel, slabel))
            parts.append("<thead><tr><th>Model</th>" + "".join("<th>%s</th>" % m for m in METRICS) + "</tr></thead><tbody>")
            maxes = {m: max(idx[(task, scope, mo[0], m)]["mean"] for mo in MODELS) for m in METRICS}
            for model, _ in MODELS:
                tr = ' class="ours"' if model.startswith("DAFE") else ""
                parts.append("<tr%s><td>%s</td>" % (tr, model))
                for m in METRICS:
                    parts.append(cell(idx[(task, scope, model, m)], maxes[m]))
                parts.append("</tr>")
            parts.append("</tbody></table>")
    parts.append("</body></html>")
    p = OUT_DIR / ("full_metrics_mean_std%s.html" % suffix)
    p.write_text("\n".join(parts), encoding="utf-8")
    return p


def main():
    global MODELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", action="append", default=[],
                    help="剔除模型名，可多次传入，如 --exclude RTMDet-Ins-Tiny")
    ap.add_argument("--suffix", default="", help="输出文件名后缀，如 _no_rtmdet（默认覆盖主表）")
    args = ap.parse_args()
    MODELS = [m for m in MODELS if m[0] not in args.exclude]
    rec = build()
    for p in (write_csv(rec, args.suffix), write_json(rec, args.suffix, args.exclude),
              write_html(rec, args.suffix, args.exclude)):
        print("[out]", p)
    # 控制台打印 6 张表
    idx = {(r["task"], r["scope"], r["model"], r["metric"]): r for r in rec}
    for task, tlabel in TASKS:
        for scope, slabel in SCOPES:
            print("\n===== %s %s : mean ± std (%%) =====" % (tlabel, slabel))
            print("model".ljust(26) + " | ".join(m.center(15) for m in METRICS))
            for model, _ in MODELS:
                print(model.ljust(26) + " | ".join(
                    idx[(task, scope, model, m)]["mean_pm_std"].center(15) for m in METRICS))


if __name__ == "__main__":
    main()
