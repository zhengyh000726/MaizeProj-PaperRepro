#!/usr/bin/env bash
# ============================================================
# RTMDet-Ins-Tiny 在 maize 数据集上部署/训练/评估 一键脚本
# 用法: 把 rtmdet_deploy 整个文件夹上传到服务器 MaizeProj/ 下, 然后:
#   cd ~/MaizeProj/rtmdet_deploy && bash run_all.sh
# ============================================================
set -e
PROJ_ROOT=$(cd "$(dirname "$0")/.." && pwd)   # MaizeProj 根目录
cd "$PROJ_ROOT"
echo "项目根目录: $PROJ_ROOT"

ENV_NAME=rtmdet

# ---------- 1. 创建环境 ----------
if ! conda env list | grep -q "^$ENV_NAME "; then
  conda create -n $ENV_NAME python=3.10 -y
fi
source activate $ENV_NAME 2>/dev/null || conda activate $ENV_NAME

# PyTorch: 默认装官方最新 CUDA 版; 如服务器 CUDA 版本不同, 参照 pytorch.org 换 index-url
python -c "import torch" 2>/dev/null || pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -U openmim
mim install "mmengine>=0.10.0"
pip install pycocotools pillow opencv-python

# ---------- 2. 安装 mmdetection ----------
if [ ! -d mmdetection ]; then
  git clone https://github.com/open-mmlab/mmdetection.git mmdetection \
    || git clone https://gitee.com/open-mmlab/mmdetection.git mmdetection
fi
pip install -v -e mmdetection
# mmcv 需与 torch/cuda 匹配, mim 自动选择预编译轮子
mim install "mmcv>=2.0.0"

# ---------- 3. 数据与配置就位 ----------
# COCO 标注已随包附带在 rtmdet_deploy/annotations/, 复制到数据集目录
mkdir -p datasets/maize/annotations
cp rtmdet_deploy/annotations/*.json datasets/maize/annotations/
cp rtmdet_deploy/rtmdet-ins-tiny_maize.py mmdetection/configs/rtmdet/

# ---------- 4. 下载官方 COCO 预训练权重 ----------
CKPT=rtmdet-ins_tiny_8xb32-300e_coco_20221130_151727-ec670f7e.pth
if [ ! -f "rtmdet_deploy/$CKPT" ]; then
  wget -O "rtmdet_deploy/$CKPT" \
    "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet-ins_tiny_8xb32-300e_coco/$CKPT" \
    || echo "[提示] wget 失败, 请手动下载权重放入 rtmdet_deploy/"
fi
# config 里 load_from 支持 URL 自动下载, 本地已存在则直接用本地文件更稳
python - <<'EOF'
from pathlib import Path
cfg = Path("mmdetection/configs/rtmdet/rtmdet-ins-tiny_maize.py")
txt = cfg.read_text(encoding="utf-8")
local = sorted(Path("rtmdet_deploy").glob("rtmdet-ins_tiny*.pth"))
if local:
    txt = txt.replace(
        "load_from = 'https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet-ins_tiny_8xb32-300e_coco/rtmdet-ins_tiny_8xb32-300e_coco_20221130_151727-ec670f7e.pth'",
        f"load_from = '../rtmdet_deploy/{local[0].name}'")
    cfg.write_text(txt, encoding="utf-8")
    print("load_from 已指向本地权重:", local[0].name)
EOF

# ---------- 5. 训练 ----------
cd mmdetection
python tools/train.py configs/rtmdet/rtmdet-ins-tiny_maize.py
BEST=$(ls -t runs/rtmdet-ins-tiny_maize/epoch_*.pth | head -1)
echo "使用最优/最新 checkpoint: $BEST"

# ---------- 6. 测试集评估(P/R/mAP) ----------
python ../rtmdet_deploy/eval_pr_rtmdet.py \
  --config configs/rtmdet/rtmdet-ins-tiny_maize.py \
  --checkpoint "$BEST" \
  --gt ../datasets/maize/annotations/test_coco.json \
  --images ../datasets/maize/test/images \
  --conf 0.25 \
  --out ../rtmdet_deploy/rtmdet_test_result.json

# ---------- 7. 测试集可视化(与 ultralytics 同配色) ----------
python ../rtmdet_deploy/visualize_rtmdet.py \
  --config configs/rtmdet/rtmdet-ins-tiny_maize.py \
  --checkpoint "$BEST" \
  --images ../datasets/maize/test/images \
  --out ../visualization/rtmdet-ins-tiny \
  --conf 0.25

echo ""
echo "=============================================="
echo "全部完成！"
echo "  评估指标: MaizeProj/rtmdet_deploy/rtmdet_test_result.json"
echo "  可视化:   MaizeProj/visualization/rtmdet-ins-tiny/"
echo "把 visualization/rtmdet-ins-tiny 拷回本地后, 可将其加入对比大图。"
echo "=============================================="
