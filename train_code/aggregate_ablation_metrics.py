# -*- coding: utf-8 -*-
"""消融实验 (论文 Table 7/8 口径) 的 3 种子 mean±std 汇总表。

4 个变体 × 3 个随机种子 (42/0/1) × Mask × (all / maize / weed)，指标 P/R/F1/AP50/AP50-95。
数据来源（全部为同口径 eval_811.py 的 test 评估产物，本脚本只读）:
  - runs/test_eval/811/eval.json                  s42 的 4 个消融变体
  - runs/test_eval/seeds_3seed/eval.json           Baseline / DAFE-YOLO 的 s0、s1
  - runs/test_eval/ablation_seeds/eval.json        新补的 C2PSCA / LSKA 的 s0、s1
Params (M) 取 rtmdet_deploy/repro/ablation_params.json 的 fused 值（与论文 Table 7/8 一致），
不随种子变化。F1 = 2PR/(P+R)；std 为跨种子样本标准差 (ddof=1)，n=3。
输出 ablation_mean_std.csv / .json / .html 到 runs/test_eval/seeds_3seed/。
"""
import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs/test_eval/seeds_3seed"
EVAL_DIR = ROOT / "runs/test_eval"

VARIANTS = [
    ("Baseline", "baseline"),
    ("+GSA-SPPF", "LSKA"),
    ("+C2PSCA", "C2PSCA"),
    ("DAFE-YOLO", "LSKAwithC2PSCA"),
]
PARAM_NAME = {
    "Baseline": "Baseline",
    "+GSA-SPPF": "+PGSA-SPPF",
    "+C2PSCA": "+C2PSCA",
    "DAFE-YOLO": "+PGSA-SPPF+C2PSCA",
}
SEEDS = ["42", "0", "1"]
SCOPES = [("all", "All classes"), ("maize", "Maize"), ("weed", "Weed")]
METRICS = ["P", "R", "F1", "AP50", "AP50-95"]
FIELD = {"P": "P", "R": "R", "AP50": "mAP50", "AP50-95": "mAP50-95"}


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def load_rows():
    rows = {}
    for p in (EVAL_DIR / "811/eval.json",
              EVAL_DIR / "seeds_3seed/eval.json",
              EVAL_DIR / "ablation_seeds/eval.json"):
        if p.exists():
            for r in json.loads(p.read_text(encoding="utf-8"))["rows"]:
                rows[r["run"]] = r
    return rows


def load_params():
    p = ROOT / "rtmdet_deploy/repro/ablation_params.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return {m["name"]: round(m["fused"] / 1e6, 3) for m in d["models"]}


def value(rows, tag, seed, scope, metric):
    run = "%s_811_s%s" % (tag, seed)
    if run not in rows:
        raise SystemExit("缺少 %s 的评估结果，无法生成完整表格" % run)
    r = rows[run]
    pre = "test_mask_%s_" % scope
    if metric == "F1":
        return f1(r[pre + "P"], r[pre + "R"])
    return r[pre + FIELD[metric]]


def build():
    rows, params = load_rows(), load_params()
    out = []
    for scope, slabel in SCOPES:
        for variant, tag in VARIANTS:
            for metric in METRICS:
                v = [value(rows, tag, s, scope, metric) for s in SEEDS]
                mean, std = st.mean(v), st.stdev(v)
                out.append(dict(scope=scope, scope_label=slabel, variant=variant,
                                params_M=params[PARAM_NAME[variant]], metric=metric,
                                s42=round(v[0], 4), s0=round(v[1], 4), s1=round(v[2], 4),
                                mean=round(mean, 4), std=round(std, 4), n=3,
                                mean_pm_std="%.2f ± %.2f" % (mean, std)))
    return out


def write_csv(records):
    p = OUT_DIR / "ablation_mean_std.csv"
    cols = ["scope", "variant", "params_M", "metric", "s42", "s0", "s1",
            "mean", "std", "n", "mean_pm_std"]
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)
    return p


def write_json(records):
    p = OUT_DIR / "ablation_mean_std.json"
    p.write_text(json.dumps(dict(
        description="Ablation (Table 7/8 + maize): 4 variants x 3 seeds (42/0/1) x Mask x all/maize/weed, mean ± std (%), n=3",
        protocol="ultralytics 8.4.189 val on fixed 8:1:1 test (89 images), imgsz=640, batch=16; "
                 "trained with train_811.py (400e / batch64 / imgsz640 / optimizer=auto(AdamW) / cos_lr / "
                 "close_mosaic=10 / cache=ram / deterministic / patience=0 / seed 42,0,1); "
                 "F1=2PR/(P+R); std ddof=1; Params(M) = fused params from ablation_params.json",
        sources=["runs/test_eval/811/eval.json", "runs/test_eval/seeds_3seed/eval.json",
                 "runs/test_eval/ablation_seeds/eval.json",
                 "rtmdet_deploy/repro/ablation_params.json"],
        records=records), indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def write_html(records):
    idx = {(r["scope"], r["variant"], r["metric"]): r for r in records}
    params = {r["variant"]: r["params_M"] for r in records}
    parts = []
    parts.append("""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>消融实验 mean ± std (n = 3)</title>
<style>
body{font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif;margin:28px;color:#1f2328;background:#fff}
h1{font-size:20px;margin:0 0 6px}h2{font-size:16px;margin:26px 0 8px;padding-bottom:5px;border-bottom:2px solid #d0d7de}
.note{font-size:12.5px;color:#57606a;line-height:1.7;margin-bottom:18px;background:#f6f8fa;padding:10px 14px;border-left:3px solid #0969da}
table{border-collapse:collapse;font-size:13px;margin-bottom:6px;width:100%;max-width:1000px}
th,td{border:1px solid #d0d7de;padding:6px 10px;text-align:center}
th{background:#f6f8fa;font-weight:600}td:first-child,th:first-child{text-align:left}
tr.ours td{background:#f0f7ff}td.best{font-weight:700;color:#0969da}
caption{caption-side:top;text-align:left;font-size:13px;font-weight:600;padding:6px 0;color:#24292f}
</style></head><body>""")
    parts.append("<h1>消融实验 — Mask 指标 mean ± std (n = 3)</h1>")
    parts.append("""<div class="note">
4 个变体 × 3 个随机种子（42 / 0 / 1），单位 %；all 对应论文 Table 7，weed 对应 Table 8，<b>maize 单类为本次补充表</b>（论文原表未列）。all 为两类 macro 平均，maize / weed 为逐类指标。<br>
口径：固定 8:1:1 划分的 test 集（89 张），train_811.py 训练（400e / batch64 / imgsz640 / optimizer=auto / cos_lr / close_mosaic=10 / cache=ram / deterministic / patience=0），eval_811.py 同口径评估。<br>
F1 = 2PR/(P+R)；std 为跨种子样本标准差（ddof=1），不是跨折。Params (M) 为 fused 参数量，不随种子变化（取自 ablation_params.json，与论文 Table 7/8 一致）。<br>
蓝色加粗 = 该列均值最高；浅蓝行 = DAFE-YOLO（完整模型）。+GSA-SPPF 对应历史 LSKA 变体，DAFE-YOLO 对应 LSKAwithC2PSCA。
</div>""")
    for scope, slabel in SCOPES:
        parts.append("<h2>%s</h2>" % slabel)
        cap = {"all": "Table 7", "weed": "Table 8"}.get(scope, "补充表（maize 单类）")
        parts.append('<table><caption>%s — Mask %s</caption>' % (cap, slabel))
        parts.append("<thead><tr><th>Variant</th><th>Params (M)</th>" +
                     "".join("<th>%s</th>" % m for m in METRICS) + "</tr></thead><tbody>")
        maxes = {m: max(idx[(scope, v[0], m)]["mean"] for v in VARIANTS) for m in METRICS}
        for variant, _ in VARIANTS:
            tr = ' class="ours"' if variant == "DAFE-YOLO" else ""
            parts.append("<tr%s><td>%s</td><td>%.3f</td>" % (tr, variant, params[variant]))
            for m in METRICS:
                rec = idx[(scope, variant, m)]
                cls = ' class="best"' if abs(rec["mean"] - maxes[m]) < 1e-9 else ""
                parts.append("<td%s>%s</td>" % (cls, rec["mean_pm_std"]))
            parts.append("</tr>")
        parts.append("</tbody></table>")
    parts.append("</body></html>")
    p = OUT_DIR / "ablation_mean_std.html"
    p.write_text("\n".join(parts), encoding="utf-8")
    return p


def main():
    rec = build()
    for p in (write_csv(rec), write_json(rec), write_html(rec)):
        print("[out]", p)
    idx = {(r["scope"], r["variant"], r["metric"]): r for r in rec}
    params = {r["variant"]: r["params_M"] for r in rec}
    for scope, slabel in SCOPES:
        print("\n===== Mask %s : mean ± std (%%) =====" % slabel)
        print("variant".ljust(16) + "Params".center(9) + " | ".join(m.center(15) for m in METRICS))
        for variant, _ in VARIANTS:
            print(variant.ljust(16) + ("%.3f" % params[variant]).center(9) + " | ".join(
                idx[(scope, variant, m)]["mean_pm_std"].center(15) for m in METRICS))


if __name__ == "__main__":
    main()
