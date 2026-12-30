#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/home/zhengyuhan/MaizeProj")
LOGDIR = ROOT / "train_code/seed_logs"
STATE = LOGDIR / "scheduler_state.json"
SLOG = LOGDIR / "scheduler.log"
ALLDONE = LOGDIR / "ALL_DONE"
YPY = "/home/zhengyuhan/miniconda3/envs/yolo26/bin/python"
NGPU = 8
TOTAL_MEM = 40960           # MiB per A100-PCIE-40GB
MAX_CONCURRENT = 4
MAX_ATTEMPTS = 10
POLL = 90

TASKS = [
    ("baseline_s0", "cd {root} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; " + YPY +
     " train_code/train_811.py --model ultralytics/cfg/models/26/yolo26-seg.yaml --seed 0 --device {gpu}",
     "runs/maize811/baseline_811_s0_result.json", 14500, 6100),
    ("baseline_s1", "cd {root} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; " + YPY +
     " train_code/train_811.py --model ultralytics/cfg/models/26/yolo26-seg.yaml --seed 1 --device {gpu}",
     "runs/maize811/baseline_811_s1_result.json", 14500, 6100),
    ("ours_s0", "cd {root} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; " + YPY +
     " train_code/train_811.py --model ultralytics/cfg/models/26/yolo26-seg-LSKAwithC2PSCA.yaml --seed 0 --device {gpu}",
     "runs/maize811/LSKAwithC2PSCA_811_s0_result.json", 14500, 6170),
    ("ours_s1", "cd {root} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; " + YPY +
     " train_code/train_811.py --model ultralytics/cfg/models/26/yolo26-seg-LSKAwithC2PSCA.yaml --seed 1 --device {gpu}",
     "runs/maize811/LSKAwithC2PSCA_811_s1_result.json", 14500, 6170),
    ("v8n_s0", "cd {root} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; " + YPY +
     " train_code/train_contrast.py --models yolov8n-seg --seed 0 --device {gpu}",
     "runs/contrast811/yolov8n-seg_811_s0_result.json", 13300, 3090),
    ("v8n_s1", "cd {root} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; " + YPY +
     " train_code/train_contrast.py --models yolov8n-seg --seed 1 --device {gpu}",
     "runs/contrast811/yolov8n-seg_811_s1_result.json", 13300, 3090),
    ("v11n_s0", "cd {root} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; " + YPY +
     " train_code/train_contrast.py --models yolo11n-seg --seed 0 --device {gpu}",
     "runs/contrast811/yolo11n-seg_811_s0_result.json", 13300, 3160),
    ("v11n_s1", "cd {root} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; " + YPY +
     " train_code/train_contrast.py --models yolo11n-seg --seed 1 --device {gpu}",
     "runs/contrast811/yolo11n-seg_811_s1_result.json", 13300, 3160),
]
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
    return subprocess.run(f"tmux has-session -t seed_{key} 2>/dev/null",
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
        return json.loads(STATE.read_text(encoding="utf-8"))
    st = {"tasks": {k: {"status": "pending", "gpu": None, "attempts": 0,
                        "started": None, "finished": None} for k in TASK_MAP}}
    st["tasks"]["v8n_s0"] = {"status": "running", "gpu": 6, "attempts": 1,
                             "started": datetime.now().isoformat(timespec="seconds"),
                             "finished": None}
    return st


def save_state(st):
    STATE.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")


def launch(key, gpu, st):
    _, tmpl, _, _, _ = TASK_MAP[key]
    cmd = tmpl.format(root=str(ROOT), gpu=gpu)
    logp = LOGDIR / f"{key}.log"
    runner = LOGDIR / f"{key}.sh"
    runner.write_text("#!/bin/bash\n" + cmd + f" > {logp} 2>&1\n"
                      f"echo DONE_RC=$? >> {logp}\n", encoding="utf-8")
    runner.chmod(0o755)
    rc = subprocess.run(f"tmux new-session -d -s seed_{key} 'bash {runner}'",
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
        logp = LOGDIR / f"{key}.log"
        tail = "\n".join(logp.read_text(encoding="utf-8", errors="ignore").splitlines()[-5:]) if logp.exists() else ""
        marker = ROOT / TASK_MAP[key][2]
        ok = marker.exists()
        rec["status"] = "done" if ok else "failed"
        rec["finished"] = datetime.now().isoformat(timespec="seconds")
        changed = True
        log(f"[{'DONE' if ok else 'FAILED'}] {key} (GPU {rec['gpu']}), marker={'ok' if marker.exists() else 'missing'}, tail={tail[-160:]!r}")
    if changed:
        save_state(st)


def main():
    LOGDIR.mkdir(parents=True, exist_ok=True)
    st = load_state()
    save_state(st)
    log("=== scheduler start ===")
    log("tasks=" + ",".join(TASK_MAP))
    while True:
        sync_finished(st)
        pending = [k for k, v in st["tasks"].items() if v["status"] in ("pending", "failed")
                   and v["attempts"] < MAX_ATTEMPTS]
        running = [k for k, v in st["tasks"].items() if v["status"] == "running"]
        if not running and all(v["status"] == "done" for v in st["tasks"].values()):
            ALLDONE.write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
            log("=== ALL_DONE ===")
            break
        if not pending and not running:
            bad = [k for k, v in st["tasks"].items() if v["status"] != "done"]
            log(f"[BLOCKED] 重试耗尽仍未完成: {bad}；等待人工干预，不写 ALL_DONE")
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
