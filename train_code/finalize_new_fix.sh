#!/bin/bash
# 修复 finalize_new.sh 的两处路径问题；不重跑任何训练 / 不重跑 v12 评估
#  1) s42 的真实权重在自动递增目录 v5n-seg_811_s423 (opt.yaml seed=42, 400e 完成)
#  2) export_preds.py 在 yolov5_v7/ 下执行，--canvases/--out 必须用绝对路径
set -u
ROOT=/home/zhengyuhan/MaizeProj
cd "$ROOT" || exit 1
LOG=train_code/seed_logs/finalize_new_fix.log
PY=$HOME/miniconda3/envs/yolo26/bin/python
VDIR=$ROOT/yolov5_v7
DEPS=$VDIR/deps
OUT=$ROOT/rtmdet_deploy/repro
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec >> "$LOG" 2>&1
echo "=== finalize_new_fix start $(date) ==="
for s in 42 0 1; do
  if [ "$s" = "42" ]; then
    W=$VDIR/runs/maize811/v5n-seg_811_s423/weights/best.pt
  else
    W=$VDIR/runs/maize811/v5n-seg_811_s$s/weights/best.pt
  fi
  NPZ=$OUT/v5_preds_s$s.npz
  JS=$OUT/v5_perclass_s$s.json
  [ -f "$W" ] || { echo "MISSING WEIGHT s$s : $W"; exit 1; }
  echo "--- v5 s$s  weights=$W"
  (cd "$VDIR" && PYTHONPATH="$DEPS" $PY export_preds.py \
      --weights "$W" --canvases "$OUT/canvases_rtmdet.npz" --out "$NPZ")
  echo "V5_S${s}_INFER_RC=$?"
  [ -f "$NPZ" ] || { echo "MISSING NPZ s$s"; exit 1; }
  $PY rtmdet_deploy/repro/eval_npz_perclass.py \
      --data runs/test_eval/811/data/test.yaml --preds "$NPZ" --out "$JS" --tag "v5n-seg-s$s"
  echo "V5_S${s}_METRIC_RC=$?"
  [ -f "$JS" ] || { echo "MISSING JSON s$s"; exit 1; }
done
$PY train_code/aggregate_full_metrics.py
echo "AGG_RC=$?"
echo "FIX_DONE $(date)"
