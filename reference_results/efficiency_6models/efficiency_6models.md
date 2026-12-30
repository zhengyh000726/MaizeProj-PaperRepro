# Efficiency comparison of lightweight segmentation models (6 models, same-session benchmark)

| Model | Params (M) | GFLOPs | FPS | Inference Time (ms) | Model Size (MB) |
|---|---|---|---|---|---|
| YOLOv8n-seg | 3.385 | 11.69 | 58.3 | 17.14 | 6.8 |
| YOLO11n-seg | 2.850 | 9.40 | 48.3 | 20.70 | 5.8 |
| YOLO26n-seg | 2.704 | 8.79 | 41.2 | 24.25 | 6.4 |
| DAFE-YOLO | 2.926 | 8.96 | 41.9 | 23.85 | 6.8 |
| YOLOv5n-seg | 1.881 | 6.73 | 57.4 | 17.41 | 4.0 |
| YOLO12n-seg | 2.824 | 9.35 | 32.5 | 30.78 | 5.9 |

Protocol: bench_efficiency.py: 640x640, batch=1, conf=0.25, iou=0.7, warmup 10 / 100 iters / 3 repeats median; 4s burn-in per model; end-to-end including preprocessing + NMS

Params: fused params (project-source ultralytics 8.4.189 fuse / YOLOv5 v7.0 fuse)

GFLOPs: 2 x MACs, per-Conv2d hook at 1x3x640x640, fp32, eval
