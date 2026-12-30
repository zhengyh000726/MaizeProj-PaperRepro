#!/bin/bash
# 训练调度器 ALL_DONE 后自动执行：同口径评估 3 个 seed 的全部权重，再汇总 mean±std。
set -u
cd /home/zhengyuhan/MaizeProj
LOG=/home/zhengyuhan/MaizeProj/train_code/seed_logs/finalize.log
echo "=== finalize waiting $(date) ===" >> "$LOG"
while [ ! -f /home/zhengyuhan/MaizeProj/train_code/seed_logs/ALL_DONE ]; do sleep 120; done
echo "=== ALL_DONE detected $(date) ===" >> "$LOG"

PY=$HOME/miniconda3/envs/yolo26/bin/python
MPY=/data3/zhengyuhan/conda/envs/rtmdet/bin/python
# 共享环境下不写死卡号：ALL_DONE 那一刻选空闲显存最多的卡做评估
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
      awk -F, '{gsub(/ /,"",$1); gsub(/ /,"",$2); f=40960-$2; if(f>mx){mx=f; g=$1}} END{print g}')
echo "SELECTED_GPU=$GPU $(date)" >> "$LOG"

# 1) 12 个 YOLO 权重（4 模型 x 3 seed）走同一条 eval_811.py 评估链，保证口径一致
$PY train_code/eval_811.py \
  --weights \
    runs/maize811/baseline_811_s42 runs/maize811/baseline_811_s0 runs/maize811/baseline_811_s1 \
    runs/maize811/LSKAwithC2PSCA_811_s42 runs/maize811/LSKAwithC2PSCA_811_s0 runs/maize811/LSKAwithC2PSCA_811_s1 \
    runs/contrast811/yolov8n-seg_811_s42 runs/contrast811/yolov8n-seg_811_s0 runs/contrast811/yolov8n-seg_811_s1 \
    runs/contrast811/yolo11n-seg_811_s42 runs/contrast811/yolo11n-seg_811_s0 runs/contrast811/yolo11n-seg_811_s1 \
  --splits test --device "$GPU" --out runs/test_eval/seeds_3seed --quiet >> "$LOG" 2>&1
echo "YOLO_EVAL_RC=$?" >> "$LOG"

# 2) RTMDet seed 0/1 走 ultra_inject 三步链（画布复用；s42 已有同口径 json）
for s in 0 1; do
  mkdir -p "rtmdet_deploy/repro/s$s"
  CUDA_VISIBLE_DEVICES=$GPU $MPY rtmdet_deploy/ultra_inject.py --mode rtmdet \
    --data runs/test_eval/811/data/test.yaml \
    --config "mmdetection/configs/rtmdet/rtmdet-ins-tiny_maize_400e_s$s.py" \
    --checkpoint "mmdetection/runs/rtmdet-ins-tiny_maize_400e_s$s/epoch_400.pth" \
    --canvases rtmdet_deploy/repro/canvases_rtmdet.npz \
    --out "rtmdet_deploy/repro/s$s/preds_rtmdet_s$s.npz" >> "$LOG" 2>&1
  echo "RTMDET_S${s}_INFER_RC=$?" >> "$LOG"
  CUDA_VISIBLE_DEVICES=$GPU $PY rtmdet_deploy/ultra_inject.py --mode npz \
    --data runs/test_eval/811/data/test.yaml \
    --preds "rtmdet_deploy/repro/s$s/preds_rtmdet_s$s.npz" \
    --out "rtmdet_deploy/repro/s$s/inj_rtmdet_s$s.json" \
    --tag "rtmdet-ins-tiny-s$s" >> "$LOG" 2>&1
  echo "RTMDET_S${s}_METRIC_RC=$?" >> "$LOG"
done

# 3) 汇总 mean ± std
$PY train_code/seed_aggregate.py >> "$LOG" 2>&1
echo "AGG_RC=$? FINALIZE_DONE $(date)" >> "$LOG"
