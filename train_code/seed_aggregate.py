#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""汇总 3 个随机种子 (42/0/1) 的重复实验结果，输出 mean ± std。

口径：
- YOLO 系列：eval_811.py 同一次运行产出的 runs/test_eval/seeds_3seed/eval.json
- RTMDet：ultra_inject.py 同口径 json（s42 / s0 / s1）
- std 为样本标准差 ddof=1（n=3），mean 为 3 次算术平均
- F1 = 2PR/(P+R)，与论文表格口径一致
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path("/home/zhengyuhan/MaizeProj")
OUT = ROOT / "runs/test_eval/seeds_3seed"
SEEDS = [42, 0, 1]
METRICS = ["P", "R", "F1", "AP50", "AP50-95"]
SCOPES = ["all", "weed"]
MODELS = ["RTMDet-Ins-Tiny", "YOLOv8n-seg", "YOLO11n-seg",
          "YOLO26n-seg (baseline)", "DAFE-YOLO (Ours)"]

RUN2MODEL = {
    "baseline_811": "YOLO26n-seg (baseline)",
    "LSKAwithC2PSCA_811": "DAFE-YOLO (Ours)",
    "yolov8n-seg_811": "YOLOv8n-seg",
    "yolo11n-seg_811": "YOLO11n-seg",
}


def f1(p, r):
    return 2 * p * r / (p + r) if (p + r) else float("nan")


def yolo_rows():
    d = json.loads((OUT / "eval.json").read_text(encoding="utf-8"))
    out = {}
    for r in d["rows"]:
        run = r["run"]
        tag, _, sd = run.rpartition("_s")
        if tag not in RUN2MODEL or sd not in ("42", "0", "1"):
            continue
        m, seed = RUN2MODEL[tag], int(sd)
        for sc in SCOPES:
            pre = f"test_mask_{sc}_"
            p, r_ = r[pre + "P"], r[pre + "R"]
            out[(m, seed, sc)] = {
                "P": p, "R": r_, "F1": f1(p, r_),
                "AP50": r[pre + "mAP50"], "AP50-95": r[pre + "mAP50-95"],
            }
    return out


def rtmdet_rows():
    out = {}
    for s in SEEDS:
        p = ROOT / f"rtmdet_deploy/repro/s{s}/inj_rtmdet_s{s}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        allv = {"P": d["mask_P"] * 100, "R": d["mask_R"] * 100,
                "AP50": d["mask_mAP50"] * 100, "AP50-95": d["mask_mAP50_95"] * 100}
        w = d["per_class_mask"]["weed"]
        wv = {"P": w["P"] * 100, "R": w["R"] * 100,
              "AP50": w["mAP50"] * 100, "AP50-95": w["mAP50_95"] * 100}
        for sc, v in (("all", allv), ("weed", wv)):
            v["F1"] = f1(v["P"], v["R"])
            out[("RTMDet-Ins-Tiny", s, sc)] = v
    return out


def main():
    data = {}
    data.update(yolo_rows())
    data.update(rtmdet_rows())
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in MODELS:
        for sc in SCOPES:
            for mk in METRICS:
                vals = [data.get((m, s, sc), {}).get(mk) for s in SEEDS]
                ok = [v for v in vals if v is not None and not math.isnan(v)]
                mean = sum(ok) / len(ok) if ok else float("nan")
                std = (math.sqrt(sum((v - mean) ** 2 for v in ok) / (len(ok) - 1))
                       if len(ok) > 1 else float("nan"))
                rows.append(dict(model=m, scope=sc, metric=mk,
                                  s42=vals[0], s0=vals[1], s1=vals[2],
                                  mean=mean, std=std, n=len(ok),
                                  mean_pm_std=f"{mean:.2f} ± {std:.2f}"))

    with (OUT / "mean_std.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else (round(v, 4) if isinstance(v, float) else v))
                        for k, v in r.items()})
    (OUT / "mean_std.json").write_text(
        json.dumps({"seeds": SEEDS, "std": "sample std (ddof=1)",
                    "protocol": "fixed 8:1:1 split, 3 random seeds, same test set & validator",
                    "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    for sc in SCOPES:
        print(f"\n===== Table {4 if sc == 'all' else 5}: {sc} classes, mean ± std (%) =====")
        print(f"{'Model':<25}" + "".join(f"{m:>18}" for m in METRICS))
        for m in MODELS:
            line = f"{m:<25}"
            for mk in METRICS:
                r = next(x for x in rows if x["model"] == m and x["scope"] == sc and x["metric"] == mk)
                line += f"{r['mean_pm_std']:>18}"
            print(line)
    print(f"\n[out] {OUT / 'mean_std.csv'}\n[out] {OUT / 'mean_std.json'}")


if __name__ == "__main__":
    main()
