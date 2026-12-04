# -*- coding: utf-8 -*-
# RTMDet-Ins-Tiny 在 maize 数据集上的微调配置（400 epochs，与 YOLO 基线对齐）
from pathlib import Path as _Path

_base_ = './rtmdet-ins_tiny_8xb32-300e_coco.py'

# 便携路径：相对于本仓库根目录，不依赖服务器账号目录
_ROOT = _Path(__file__).resolve().parents[3]
load_from = str(_ROOT / 'rtmdet_deploy' / 'rtmdet-ins_tiny_8xb32-300e_coco_20221130_151727-ec670f7e.pth')

work_dir = 'runs/rtmdet-ins-tiny_maize_400e'

# ---------------- 数据集 ----------------
data_root = str(_ROOT / 'datasets' / 'maize') + '/'
class_names = ('maize', 'weed')

model = dict(bbox_head=dict(num_classes=2))

train_dataloader = dict(
    batch_size=32,          # A100-40G 可承受; OOM 则改 16 并把 lr 减半
    num_workers=8,
    persistent_workers=True,
    dataset=dict(
        data_root=data_root,
        ann_file='annotations/train_coco.json',
        data_prefix=dict(img='train/images'),
        metainfo=dict(classes=class_names)))

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='annotations/valid_coco.json',
        data_prefix=dict(img='valid/images'),
        metainfo=dict(classes=class_names)))
test_dataloader = val_dataloader

val_evaluator = dict(
    ann_file=data_root + 'annotations/valid_coco.json')
test_evaluator = dict(
    ann_file=data_root + 'annotations/test_coco.json')

# ---------------- 单卡超参 ----------------
# 官方 8 卡 x batch32 = 256，lr=0.004；单卡 batch32 线性缩放 => lr=0.0005
max_epochs = 400
stage2_num_epochs = 20
base_lr = 0.0005
interval = 10

# 关闭自动线性缩放，避免与上面手算的 lr 叠加
auto_scale_lr = dict(enable=False, base_batch_size=256)

train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=interval,
    dynamic_intervals=[(max_epochs - stage2_num_epochs, 1)])

optim_wrapper = dict(optimizer=dict(lr=base_lr))

param_scheduler = [
    dict(type='LinearLR', start_factor=1.0e-5, by_epoch=False, begin=0, end=1000),
    dict(type='CosineAnnealingLR', eta_min=base_lr * 0.05,
         begin=max_epochs // 2, end=max_epochs, T_max=max_epochs // 2,
         by_epoch=True, convert_to_iter_based=True),
]

default_hooks = dict(
    checkpoint=dict(interval=interval, max_keep_ckpts=3))
