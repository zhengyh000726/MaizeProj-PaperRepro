# -*- coding: utf-8 -*-
# RTMDet-Ins-Tiny 在 maize 数据集上的微调配置
# 放置位置: mmdetection/configs/rtmdet/rtmdet-ins-tiny_maize.py
# 继承官方 rtmdet-ins_tiny_8xb32-300e_coco, 仅改类别数、数据集路径与单卡超参

_base_ = './rtmdet-ins_tiny_8xb32-300e_coco.py'

# 官方 COCO 预训练权重(骨干+检测头联合微调, 类别数不匹配的层会被跳过并警告, 属正常现象)
load_from = 'https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet-ins_tiny_8xb32-300e_coco/rtmdet-ins_tiny_8xb32-300e_coco_20221130_151727-ec670f7e.pth'

work_dir = 'runs/rtmdet-ins-tiny_maize'

# ---------------- 数据集 ----------------
# 假设 mmdetection 克隆在 MaizeProj/mmdetection 下, 数据集在 MaizeProj/datasets/maize
data_root = '../datasets/maize/'
class_names = ('maize', 'weed')

model = dict(bbox_head=dict(num_classes=2))

train_dataloader = dict(
    batch_size=32,          # 约 18GB 显存; 若 OOM 改 16 并把 lr 减半
    num_workers=8,
    persistent_workers=True,
    dataset=dict(
        data_root=data_root,
        ann_file='annotations/train_coco.json',
        data_prefix=dict(img_path='train/images'),
        metainfo=dict(classes=class_names)))

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='annotations/valid_coco.json',
        data_prefix=dict(img_path='valid/images'),
        metainfo=dict(classes=class_names)))
test_dataloader = val_dataloader

val_evaluator = dict(
    ann_file=data_root + 'annotations/valid_coco.json')
test_evaluator = dict(
    ann_file=data_root + 'annotations/test_coco.json')

# ---------------- 单卡超参 ----------------
# 官方 8 卡×batch32 总 batch=256, lr=0.004; 单卡 batch32 按线性缩放 lr=0.0005
max_epochs = 300
stage2_num_epochs = 20
base_lr = 0.0005
interval = 10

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
