import sys, types
import ultralytics.nn as unn
from ultralytics.nn.modules.block import C2PSCA, CoAtt, PSCABlock
from ultralytics.nn.spp.LSKA import LSKA, SPPF_LSKA
from ultralytics import YOLO

pkg = types.ModuleType("ultralytics.nn.custom"); pkg.__path__ = []
lska = types.ModuleType("ultralytics.nn.custom.lska"); lska.LSKA, lska.SPPF_LSKA = LSKA, SPPF_LSKA
c2p = types.ModuleType("ultralytics.nn.custom.c2psca"); c2p.C2PSCA, c2p.CoAtt, c2p.PSCABlock = C2PSCA, CoAtt, PSCABlock
pkg.lska, pkg.c2psca = lska, c2p
sys.modules.update({"ultralytics.nn.custom": pkg, "ultralytics.nn.custom.lska": lska,
                    "ultralytics.nn.custom.c2psca": c2p})
unn.custom = pkg

MODELS = [
    ("YOLOv8n-seg", "runs/contrast811/yolov8n-seg_811_s42/weights/best.pt"),
    ("YOLO11n-seg", "runs/contrast811/yolo11n-seg_811_s42/weights/best.pt"),
    ("YOLO26n-seg(base)", "runs/maize811/baseline_811_s42/weights/best.pt"),
    ("+LSKA", "runs/maize811/LSKA_811_s42/weights/best.pt"),
    ("+C2PSCA", "runs/maize811/C2PSCA_811_s42/weights/best.pt"),
    ("+fuse", "runs/maize811/fuse_811_s42/weights/best.pt"),
    ("Ours(LSKA+C2PSCA)", "runs/maize811/LSKAwithC2PSCA_811_s42/weights/best.pt"),
]

print("%-20s %10s %10s %10s" % ("model", "train(M)", "fuse(M)", "fuse-prune(M)"))
for name, w in MODELS:
    try:
        m = YOLO(w)
        net = m.model
        raw = sum(p.numel() for p in net.parameters())
        h = net.model[-1]
        branch = 0
        for attr in ("cv2", "cv3", "cv4"):
            v = getattr(h, attr, None)
            if v is not None:
                branch += sum(p.numel() for p in v.parameters())
        net.fuse()
        fused = sum(p.numel() for p in net.parameters())
        pruned = fused - branch
        print("%-20s %10.3f %10.3f %10.3f" % (name, raw / 1e6, fused / 1e6, pruned / 1e6))
    except Exception as e:
        print("%-20s ERROR %s" % (name, str(e)[:80]))
print("ABL_DONE")
