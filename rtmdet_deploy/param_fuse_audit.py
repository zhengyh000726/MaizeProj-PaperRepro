import sys, types
import ultralytics.nn as unn
from ultralytics.nn.modules.block import C2PSCA, CoAtt, PSCABlock
from ultralytics.nn.spp.LSKA import LSKA, SPPF_LSKA
from ultralytics import YOLO

# 兼容旧权重里的 ultralytics.nn.custom.lska / .c2psca 引用
pkg = types.ModuleType("ultralytics.nn.custom")
pkg.__path__ = []
lska = types.ModuleType("ultralytics.nn.custom.lska")
lska.LSKA, lska.SPPF_LSKA = LSKA, SPPF_LSKA
c2p = types.ModuleType("ultralytics.nn.custom.c2psca")
c2p.C2PSCA, c2p.CoAtt, c2p.PSCABlock = C2PSCA, CoAtt, PSCABlock
pkg.lska, pkg.c2psca = lska, c2p
sys.modules.update({"ultralytics.nn.custom": pkg,
                    "ultralytics.nn.custom.lska": lska,
                    "ultralytics.nn.custom.c2psca": c2p})
unn.custom = pkg

MODELS = [
    ("YOLOv8n-seg", "runs/contrast811/yolov8n-seg_811_s42/weights/best.pt"),
    ("YOLO11n-seg", "runs/contrast811/yolo11n-seg_811_s42/weights/best.pt"),
    ("YOLO26n-seg", "runs/maize811/baseline_811_s42/weights/best.pt"),
    ("Ours(LSKA+C2PSCA)", "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt"),
]

print("%-20s %12s %12s %10s" % ("model", "params(训练)", "params(fuse)", "buffers"))
for name, w in MODELS:
    m = YOLO(w)
    net = m.model
    raw = sum(p.numel() for p in net.parameters())
    buf = sum(b.numel() for b in net.buffers())
    try:
        net.fuse()
        fused = sum(p.numel() for p in net.parameters())
    except Exception as e:
        fused = -1
        print("   fuse error:", e)
    print("%-20s %12d %12d %10d   -> %.3fM / %.3fM"
          % (name, raw, fused, buf, raw / 1e6, fused / 1e6))
print("FUSE_DONE")
