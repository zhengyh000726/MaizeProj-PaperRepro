#!/bin/bash
set -u
ROOT=/home/zhengyuhan/MaizeProj
cd "$ROOT" || exit 1
LOG=train_code/seed_logs/finalize_ablation.log
PY=$HOME/miniconda3/envs/yolo26/bin/python

exec >> "$LOG" 2>&1
echo "=== finalize_ablation start $(date) ==="

while [ ! -f train_code/seed_logs/ALL_DONE_ABLATION ]; do sleep 120; done
echo "ALL_DONE_ABLATION detected $(date)"

GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
      awk -F, '{gsub(/ /,"",$1); gsub(/ /,"",$2); f=40960-$2; if(f>mx){mx=f; g=$1}} END{print g}')
echo "SELECTED_GPU=$GPU"
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p runs/test_eval/ablation_seeds
$PY train_code/eval_811.py \
  --weights runs/maize811/C2PSCA_811_s0 \
            runs/maize811/C2PSCA_811_s1 \
            runs/maize811/LSKA_811_s0 \
            runs/maize811/LSKA_811_s1 \
  --splits test --device 0 --out runs/test_eval/ablation_seeds --quiet
echo "ABL_EVAL_RC=$?"

$PY train_code/aggregate_ablation_metrics.py
echo "ABL_AGG_RC=$?"
echo "FINALIZE_ABLATION_DONE $(date)"
