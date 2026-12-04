import sys, json, torch
from ultralytics import YOLO

paths = sys.argv[1:]
rows = []
for p in paths:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    ta = ck.get("train_args", {}) or {}
    m = YOLO(p)
    net = m.model
    total = sum(x.numel() for x in net.parameters())
    train = sum(x.numel() for x in net.parameters() if x.requires_grad)
    buf = sum(x.numel() for x in net.buffers())
    # per-module (top-level sequential)
    detail = []
    for i, mod in enumerate(net.model):
        n = sum(x.numel() for x in mod.parameters())
        detail.append((i, mod.__class__.__name__, n))
    rows.append(dict(
        path=p,
        name=str(net.model[-1].__class__.__name__),
        yaml=getattr(ck.get("model", None), "yaml", {}).get("yaml_file") if isinstance(ck.get("model"), torch.nn.Module) else None,
        cfg=ck.get("model").yaml.get("yaml_file") if hasattr(ck.get("model"), "yaml") else None,
        train_model=ta.get("model"),
        total=total, trainable=train, buffers=buf,
        with_buf=total + buf,
        nc=net.model[-1].nc, detail=detail,
    ))

for r in rows:
    print("=" * 78)
    print("FILE :", r["path"])
    print("head :", r["name"], " nc =", r["nc"])
    print("yaml :", r["cfg"], "| train_args.model =", r["train_model"])
    print("params total = %d (%.3f M)  trainable = %d  buffers(BN等) = %d  total+buf = %.3f M"
          % (r["total"], r["total"] / 1e6, r["trainable"], r["buffers"], r["with_buf"] / 1e6))
    print("-- per-module --")
    for i, cls, n in r["detail"]:
        if n > 0:
            print("   [%2d] %-22s %10d  (%.4f M)" % (i, cls, n, n / 1e6))
json.dump(rows, open("/tmp/param_audit.json", "w"), indent=1, default=str)
print("WROTE /tmp/param_audit.json")
