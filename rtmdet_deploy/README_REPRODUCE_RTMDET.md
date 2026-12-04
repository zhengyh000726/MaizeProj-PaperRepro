# RTMDet-Ins-Tiny 指标复现说明（Table 4 口径）

> 表中 RTMDet 行的 Params / Mask P / Mask R / Mask AP50 / Mask AP50-95 / Box AP50-95 /
> Weed Mask AP50-95 / Maize Mask AP50-95，全部由本目录脚本产出。2026-11-18 按本说明完整
> 重跑一次，数字与论文表逐位一致（见文末"重跑验证"）。

## 1. 环境（两套，不能混用）

| 用途 | Python |
| --- | --- |
| ultralytics 指标管线（画布导出、指标计算、YOLO 基线） | `/home/zhengyuhan/miniconda3/envs/yolo26/bin/python`（`ultralytics` 来自 `~/YOLO26`） |
| mmdet 推理（RTMDet-Ins-Tiny） | `/data3/zhengyuhan/conda/envs/rtmdet/bin/python` |

注意：本机 `conda activate rtmdet` 不可用（该环境不在 `~/miniconda3/envs` 下）。
请用绝对路径调用，或 `export PATH=/data3/zhengyuhan/conda/envs/rtmdet/bin:$PATH`。

## 2. 输入

- 权重：`~/MaizeProj/mmdetection/runs/rtmdet-ins-tiny_maize_400e/epoch_400.pth`（400 epochs）
- 配置：`~/MaizeProj/mmdetection/configs/rtmdet/rtmdet-ins-tiny_maize_400e.py`
- 测试集：`~/MaizeProj/datasets/maize/test/images`（89 张）
- 数据 yaml：`~/MaizeProj/runs/test_eval/811/data/test.yaml`（nc=2, names=[maize, weed]）
- COCO 标注（pycocotools 口径用）：`~/MaizeProj/rtmdet_deploy/annotations/test_coco.json`

## 3. 主口径：ultralytics 内存内 val（论文 Table 4 用的就是这套）

`ultra_inject.py` 不自己实现任何指标，只把"预测从哪来"换成 RTMDet：
GT 由 `SegmentationValidator._prepare_batch` 生成，匹配用 `mask_iou` + `match_predictions`
（10 个 IoU 阈值），聚合用 `SegmentMetrics.process`（`ap_per_class` + best-F1 的 P/R）。
超参：conf=0.001, iou=0.7, max_det=300, imgsz=640, rect=True。

三步（严格按顺序，第 1、3 步用 yolo26 环境，第 2 步用 rtmdet 环境）：

```bash
cd ~/MaizeProj
PY=$HOME/miniconda3/envs/yolo26/bin/python

# ① 用 ultralytics 的 dataloader 导出 letterbox 画布（672×672，rect=True 的补边画布）
$PY rtmdet_deploy/ultra_inject.py --mode canvas \
    --data runs/test_eval/811/data/test.yaml \
    --out  rtmdet_deploy/repro/canvases_rtmdet.npz

# ② 在画布上跑 RTMDet（不做额外缩放；score_thr=0.001, max_per_img=300 与上面对齐）
export PATH=/data3/zhengyuhan/conda/envs/rtmdet/bin:$PATH
python rtmdet_deploy/ultra_inject.py --mode rtmdet \
    --data runs/test_eval/811/data/test.yaml \
    --config mmdetection/configs/rtmdet/rtmdet-ins-tiny_maize_400e.py \
    --checkpoint mmdetection/runs/rtmdet-ins-tiny_maize_400e/epoch_400.pth \
    --canvases rtmdet_deploy/repro/canvases_rtmdet.npz \
    --out rtmdet_deploy/repro/preds_rtmdet.npz

# ③ 把预测喂回 SegmentationValidator，算指标
$PY rtmdet_deploy/ultra_inject.py --mode npz \
    --data runs/test_eval/811/data/test.yaml \
    --preds rtmdet_deploy/repro/preds_rtmdet.npz \
    --out  rtmdet_deploy/repro/inj_rtmdet_repro.json \
    --tag  rtmdet-ins-tiny
```

输出一行汇总 + 一个 json：

```
RESULT rtmdet-ins-tiny boxP=82.72 boxR=81.41 boxAP50=85.01 boxAP=68.04
       maskP=82.49 maskR=80.48 maskAP50=83.96 maskAP=56.73
       weedAP50=71.97 weedAP=32.62 maizeAP=80.83
```

json 字段：`box_P/box_R/box_mAP50/box_mAP50_95`、`mask_P/mask_R/mask_mAP50/mask_mAP50_95`、
`per_class_mask.{maize,weed}.{P,R,mAP50,mAP50_95}`、`n_images`、`protocol`。

### 口径自检（可选，证明管线就是论文那套）

同一脚本 `--mode yolo --weights <某 YOLO 权重>` 会走"模型 forward → postprocess → 同一套指标"，
结果应与 `m.val()` 逐位一致。论文四个 YOLO 行就是用这个方式复核的（P/R 偏差 ≤0.05）。

### 诊断开关

`--native-grid`：GT 与预测都用 672 全分辨率算 IoU（而非 proto 的 1/4 网格）。
RTMDet 在此口径下 Mask AP50-95 = 54.30（低于 168 网格的 56.73），用来证明"降网格没有系统性亏待 RTMDet"。

## 4. 备选口径：pycocotools

想换标准 COCO 指标（或需要逐类 AP 曲线）时用这一条链路：

```bash
# 导出 COCO 格式预测（rtmdet 环境）
python rtmdet_deploy/rtmdet_dump_dets.py \
    --config mmdetection/configs/rtmdet/rtmdet-ins-tiny_maize_400e.py \
    --checkpoint mmdetection/runs/rtmdet-ins-tiny_maize_400e/epoch_400.pth \
    --gt rtmdet_deploy/annotations/test_coco.json \
    --images datasets/maize/test/images \
    --out runs/unified_eval/rtmdet_dets.json

# ① Table4 同语义：P/R 取 PR 曲线最优 F1 点，AP 用 COCOeval
python rtmdet_deploy/table4_eval.py --gt rtmdet_deploy/annotations/test_coco.json \
    --dets runs/unified_eval/rtmdet_dets.json --out runs/unified_eval/rtmdet_table4.json

# ② 固定 conf=0.25 + IoU 0.5 的 P/R（早期对比表用的口径）
python rtmdet_deploy/detailed_eval.py --gt rtmdet_deploy/annotations/test_coco.json \
    --dets runs/unified_eval/rtmdet_dets.json --out runs/unified_eval/rtmdet_detailed.json
```

已知差异：pycocotools 口径 Mask AP50-95 = 56.49，与 ultralytics 口径 56.73 相差 0.24，
互相印证（论文表用 ultralytics 口径，全表不要混用）。

## 5. 参数量

```bash
$PY rtmdet_deploy/param_audit.py <yolo 权重...>          # 训练结构 / requires_grad 口径
$PY rtmdet_deploy/param_fuse_audit.py <yolo 权重...>     # Conv-BN 融合口径
$PY rtmdet_deploy/param_ablation.py                      # 逐模块消融
```

RTMDet 参数量 = 5.615M（`nc=2, imgsz=640`，`sum(p.numel())`；BN 融合后约 5.60M）。
RTMDet-Ins 头没有 YOLO26 的 one-to-many 冗余分支，因此不存在"部署口径"缩水。

## 6. 脚本清单

| 文件 | 作用 | 产出 |
| --- | --- | --- |
| `ultra_inject.py` | 主口径：RTMDet 接入 ultralytics 内存内 val（canvas/rtmdet/npz/yolo 四种模式） | `inj_*.json` |
| `param_audit.py` / `param_fuse_audit.py` / `param_ablation.py` | 参数量三种口径 + 消融 | 控制台表格 |
| `rtmdet_dump_dets.py` | RTMDet 推理导出 COCO 预测（bbox+segm） | `rtmdet_dets.json` |
| `table4_eval.py` | best-F1 P/R + pycocotools AP（Table4 同语义） | `*_table4.json` |
| `detailed_eval.py` | conf=0.25 固定阈值 P/R + pycocotools AP | `*_detailed.json` |
| `ultra_protocol_eval.py` | 早期版本的同思路脚本（已被 `ultra_inject.py` 取代，保留备查） | — |
| `visualize_rtmdet_v2.py` | 测试集可视化（复刻 ultralytics `Results.plot()` 风格） | `visualization/rtmdet-ins-tiny_v2/` |
| `rtmdet-ins-tiny_maize.py` | 早期 300e 配置（论文用 400e，见第 2 节） | — |

## 7. 复现时最容易踩的四个坑

1. **两个环境分两步跑**：canvas/npz 模式依赖 ultralytics，rtmdet 模式依赖 mmdet，不能在一个 python 里做。
2. **rect=True 不是 640**：实际是 672 画布 + 16px 补边（gain=1.0）。GT 掩码在补边画布内生成，
   预测掩码必须贴回同一坐标系，否则 Mask AP 会从 56 掉到 21。
3. **掩码降采样必须 `mode="area"`**：双线性点采样会丢细长杂草，Mask AP 从 56.73 掉到 55.19。
4. **`pred_instances.masks` 直接是 Tensor**（没有 `.masks` 属性），取值要 `getattr(p.masks, "tensor", p.masks)`。

## 8. 重跑验证（2026-11-18）

`repro/inj_rtmdet_repro.json` 与论文表对照：

| 指标 | 重跑值 | 论文表 |
| --- | --- | --- |
| Mask P | 82.49 | 82.49 |
| Mask R | 80.48 | 80.48 |
| Mask AP50 | 83.96 | 83.96 |
| Mask AP50-95 | 56.73 | 56.73 |
| Box AP50-95 | 68.04 | 68.04 |
| Weed Mask AP50-95 | 32.62 | 32.62 |
| Maize Mask AP50-95 | 80.83 | 80.83 |

中间产物（可直接复用，不必重跑前两步）：`repro/canvases_rtmdet.npz`（86MB）、`repro/preds_rtmdet.npz`（7MB）。

## 9. 效率基准（Params / GFLOPs / FPS / 显存）

脚本：`rtmdet_deploy/bench_efficiency.py`（2026-11-19 新增）。

```bash
cd ~/MaizeProj
# YOLO 四模型（yolo26 环境）
$HOME/miniconda3/envs/yolo26/bin/python rtmdet_deploy/bench_efficiency.py --suite yolo \
    --out rtmdet_deploy/repro/bench_yolo.json --gpu 0
# RTMDet（rtmdet 环境）
/data3/zhengyuhan/conda/envs/rtmdet/bin/python rtmdet_deploy/bench_efficiency.py --suite rtmdet \
    --config mmdetection/configs/rtmdet/rtmdet-ins-tiny_maize_400e.py \
    --checkpoint mmdetection/runs/rtmdet-ins-tiny_maize_400e/epoch_400.pth \
    --out rtmdet_deploy/repro/bench_rtmdet.json --gpu 0
# 环境偏差校准（两环境各跑一次，对比同一 conv 网络的 ms）
... --suite micro --out .../bench_micro_<env>.json
```

要点：
- GFLOPs 用自研逐 Conv2d 计数器（thop 对 RTMDet 的 depthwise 头部会高估 9 倍：109G vs 实际 11.76G MACs）。
- mmdet 官方 README 的 `FLOPS(G)=11.8` 是 MACs；ultralytics 的 GFLOPs 是 2×MACs。统一按 2×MACs 报告。
- GPU 计时含 1.2s 烤机 + 3 轮取中位数（A100-PCIE 250W 功耗墙，冷热状态差 10%+）。
- 两环境 torch 版本差异经 micro-benchmark 校准为 2.3%。

## 10. 消融实验参数量（2026-11-19 新增）

脚本：`rtmdet_deploy/ablation_params.py`

```bash
cd ~/MaizeProj
PYTHONPATH=/home/zhengyuhan/MaizeProj ~/miniconda3/envs/yolo26/bin/python     rtmdet_deploy/ablation_params.py --out rtmdet_deploy/repro/ablation_params.json
```

关键：PYTHONPATH 必须指向 ~/MaizeProj，让 ultralytics 解析到训练仓库；
~/YOLO26 那份代码的 fuse() 不会删 one2one 分支，会得到偏大的 2.998M。

实测（raw / fused）：Baseline 3.0833/2.7040、+PGSA-SPPF 3.3526/2.9733、
+C2PSCA 3.0351/2.6563、+PGSA-SPPF+C2PSCA 3.3044/2.9256。
fused 即官方 2.7M 口径（Baseline 2.7040 逐位对上）。

## 11. 测试集热力图 Grad-CAM（2026-11-19 新增）

脚本：`rtmdet_deploy/cam_heatmap.py`，统一口径：head 输入层（stride 8/16/32）多尺度
Grad-CAM，S = top-100 anchor 类别得分和，三尺度归一化后等权平均。
YOLO 侧注意：载入权重后需先把 requires_grad 置 True，否则 backward 失败。
命令与结果见 results/cam_heatmap.md（本地）。
