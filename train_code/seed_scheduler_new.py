#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/home/zhengyuhan/MaizeProj")
LOGDIR = ROOT / "train_code/seed_logs"
STATE = LOGDIR / "scheduler_state_new.json"
SLOG = LOGDIR / "scheduler_new.log"
ALLDONE = LOGDIR / "ALL_DONE_NEW"
YPY = "/home/zhengyuhan/miniconda3/envs/yolo26/bin/python"
NGPU = 8
TOTAL_MEM = 40960
MAX_CONCURRENT = 4
MAX_ATTEMPTS = 10
POLL = 90

TASKS = [
    ("v12_s42", "cd {root} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; " + YPY +
     " train_code/train_contrast.py --models yolo12n-seg --seed 42 --device {gpu}",
     "runs/contrast811/yolo12n-seg_811_s42_result.json", 13300, 3100),
    ("v12_s0", "cd {root} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; " + YPY +
     " train_code/train_contrast.py --models yolo12n-seg --seed 0 --device {gpu}",
     "runs/contrast811/yolo12n-seg_811_s0_result.json", 13300, 3100),
    ("v12_s1", "cd {root} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; " + YPY +
     " train_code/train_contrast.py --models yolo12n-seg --seed 1 --device {gpu}",
     "runs/contrast811/yolo12n-seg_811_s1_result.json", 13300, 3100),
]

V5_CMD = ("cd {root}/yolov5_v7 && export PYTHONPATH={root}/yolov5_v7/deps; "
          "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; CUDA_VISIBLE_DEVICES={gpu} " + YPY +
          " segment/train.py --weights ../weights/yolov5n-seg.pt "
          "--cfg models/segment/yolov5n-seg.yaml --data data/maize811.yaml "
          "--epochs 400 --batch-size 64 --imgsz 640 --optimizer AdamW --cos-lr "
          "--seed {seed} --patience 400 --workers 8 --cache ram --noplots "
          "--project runs/maize811 --name v5n-seg_811_s{seed} "
          "&& touch ../train_code/seed_logs/new_v5_s{seed}.done")
for _s in ("42", "0", "1"):
    TASKS.append(("v5_s" + _s, V5_CMD.replace("{seed}", _s),
                  "train_code/seed_logs/new_v5_s%s.done" % _s, 13300, 3100))
TASK_MAP = {t[0]: t for t in TASKS}
PREV_FREE = {}


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with SLOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def session_alive(key):
    return subprocess.run(f"tmux has-session -t seed_new_{key} 2>/dev/null",
                          shell=True).returncode == 0


def gpu_free():
    out = sh("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits")
    free = {}
    for line in out.splitlines():
        try:
            idx, used = [int(x.strip()) for x in line.split(",")[:2]]
            free[idx] = TOTAL_MEM - used
        except Exception:
            pass
    return free


def load_state():
    if STATE.exists():
        st = json.loads(STATE.read_text(encoding="utf-8"))
        for k in TASK_MAP:
            if k not in st["tasks"]:
                st["tasks"][k] = {"status": "pending", "gpu": None, "attempts": 0,
                                 "started": None, "finished": None}
        return st
    return {"tasks": {k: {"status": "pending", "gpu": None, "attempts": 0,
                          "started": None, "finished": None} for k in TASK_MAP}}


def save_state(st):
    STATE.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")


def launch(key, gpu, st):
    _, tmpl, _, _, _ = TASK_MAP[key]
    cmd = tmpl.format(root=str(ROOT), gpu=gpu)
    logp = LOGDIR / f"new_{key}.log"
    runner = LOGDIR / f"new_{key}.sh"
    runner.write_text("#!/bin/bash\n{\n" + cmd + f"\n}} > {logp} 2>&1\n"
                      f"echo DONE_RC=$? >> {logp}\n", encoding="utf-8")
    runner.chmod(0o755)
    rc = subprocess.run(f"tmux new-session -d -s seed_new_{key} 'bash {runner}'",
                        shell=True).returncode
    if rc != 0:
        log(f"[FAIL-LAUNCH] {key} gpu={gpu}")
        return False
    st["tasks"][key].update(status="running", gpu=gpu,
                            attempts=st["tasks"][key]["attempts"] + 1,
                            started=datetime.now().isoformat(timespec="seconds"))
    save_state(st)
    log(f"[START] {key} -> GPU {gpu}  (cmd: {cmd})")
    return True


def sync_finished(st):
    changed = False
    for key, rec in st["tasks"].items():
        if rec["status"] != "running" or session_alive(key):
            continue
        logp = LOGDIR / f"new_{key}.log"
        tail = "\n".join(logp.read_text(encoding="utf-8", errors="ignore").splitlines()[-5:]) if logp.exists() else ""
        marker = ROOT / TASK_MAP[key][2]
        ok = marker.exists()
        rec["status"] = "done" if ok else "failed"
        rec["finished"] = datetime.now().isoformat(timespec="seconds")
        changed = True
        log(f"[{'DONE' if ok else 'FAILED'}] {key} (GPU {rec['gpu']}), marker={'ok' if ok else 'missing'}, tail={tail[-160:]!r}")
    if changed:
        save_state(st)


def main():
    LOGDIR.mkdir(parents=True, exist_ok=True)
    st = load_state()
    save_state(st)
    log("=== scheduler_new start ===")
    log("tasks=" + ",".join(TASK_MAP))
    while True:
        sync_finished(st)
        pending = [k for k, v in st["tasks"].items() if v["status"] in ("pending", "failed")
                   and v["attempts"] < MAX_ATTEMPTS]
        running = [k for k, v in st["tasks"].items() if v["status"] == "running"]
        if not running and all(v["status"] == "done" for v in st["tasks"].values()):
            ALLDONE.write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
            log("=== ALL_DONE_NEW ===")
            break
        if not pending and not running:
            bad = [k for k, v in st["tasks"].items() if v["status"] != "done"]
            log(f"[BLOCKED] 重试耗尽仍未完成: {bad}")
        if running:
            log(f"[STATUS] running={running} pending={pending}")
        if len(running) < MAX_CONCURRENT and pending:
            free = gpu_free()
            raw_free = dict(free)
            busy = {st["tasks"][k]["gpu"] for k in running}
            order = sorted(pending, key=lambda k: (-TASK_MAP[k][3], -TASK_MAP[k][4]))
            for key in order:
                if len(running) >= MAX_CONCURRENT:
                    break
                need = TASK_MAP[key][3]
                cand = [(g, f) for g, f in free.items() if g not in busy and f >= need
                        and (need < 20000 or PREV_FREE.get(g, 0) >= need)]
                if not cand:
                    continue
                gpu, _ = max(cand, key=lambda x: x[1])
                if launch(key, gpu, st):
                    running.append(key)
                    busy.add(gpu)
                    free[gpu] -= need
            PREV_FREE.clear()
            PREV_FREE.update(raw_free)
        time.sleep(POLL)


if __name__ == "__main__":
    main()
