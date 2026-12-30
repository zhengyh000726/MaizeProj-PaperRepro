#!/bin/bash
# 等 6 个新训练全部完成 -> 同口径评估 -> 重新生成含 7 模型的整合表
# 只写新目录/新文件；不改动已有权重、eval.json、可视化与前端。
set -u
ROOT=/home/zhengyuhan/MaizeProj
cd "$ROOT" || exit 1
LOG=train_code/seed_logs/finalize_new.log
PY=$HOME/miniconda3/envs/yolo26/bin/python
VDIR=$ROOT/yolov5_v7
DEPS=$VDIR/deps
OUT=rtmdet_deploy/repro

exec >> "$LOG" 2>&1
echo "=== finalize_new start $(date) ==="

while [ ! -f train_code/seed_logs/ALL_DONE_NEW ]; do sleep 120; done
echo "ALL_DONE_NEW detected $(date)"

# 动态挑空闲最多的卡做评估（与 seed_finalize.sh 同策略）
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
      awk -F, '{gsub(/ /,"",$1); gsub(/ /,"",$2); f=40960-$2; if(f>mx){mx=f; g=$1}} END{print g}')
echo "SELECTED_GPU=$GPU free_max=$GPU"
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1) YOLOv12n-seg 三个权重走 eval_811.py 同口径 test 评估
mkdir -p runs/test_eval/new_models
$PY train_code/eval_811.py \
  --weights runs/contrast811/yolo12n-seg_811_s42 \
            runs/contrast811/yolo12n-seg_811_s0 \
            runs/contrast811/yolo12n-seg_811_s1 \
  --splits test --device "$GPU" --out runs/test_eval/new_models --quiet
echo "V12_EVAL_RC=$?"

# 2) YOLOv5n-seg 三个权重：画布推理导出 -> 同一注入指标链
for s in 42 0 1; do
  W=$VDIR/runs/maize811/v5n-seg_811_s$s/weights/best.pt
  NPZ=$OUT/v5_preds_s$s.npz
  JS=$OUT/v5_perclass_s$s.json
  echo "--- v5 s$s  weights=$W"
  (cd "$VDIR" && PYTHONPATH="$DEPS" $PY export_preds.py \
      --weights "$W" \
      --canvases "$OUT/canvases_rtmdet.npz" \
      --out "$NPZ")
  echo "V5_S${s}_INFER_RC=$?"
  $PY rtmdet_deploy/repro/eval_npz_perclass.py \
      --data runs/test_eval/811/data/test.yaml \
      --preds "$NPZ" --out "$JS" --tag "v5n-seg-s$s"
  echo "V5_S${s}_METRIC_RC=$?"
done

# 3) 汇总 7 模型 x 6 张表
$PY train_code/aggregate_full_metrics.py
echo "AGG_RC=$?"
echo "FINALIZE_NEW_DONE $(date)"
