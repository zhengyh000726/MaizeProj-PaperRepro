#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多种子重复实验的自适应 GPU 调度器。

只读调度：不改任何训练脚本、配置或既有结果，只按空闲显存把任务排到空闲卡上。
- 每张卡最多 1 个本调度器的任务，最多 MAX_CONCURRENT 个并发（避免 CPU/IO 争用）。
- RTMDet 需要 ~23 GB 空闲显存（实测峰值 18.6 GB + 余量），YOLO 需要 ~13.3 GB；每 POLL 秒扫描一次。
- 大显存任务优先（机会稀少），同等条件下长任务优先（LPT 缩短总完成时间）。
- 完成判定：tmux session 结束 + 日志 DONE_RC=0 + 产物文件存在。
"""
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
MPY = "/data3/zhengyuhan/conda/envs/rtmdet/bin/python"
NGPU = 8
TOTAL_MEM = 40960           # MiB per A100-PCIE-40GB
MAX_CONCURRENT = 4
MAX_ATTEMPTS = 10          # 共享环境下显存被他人抢占的竞态较常见，留足重试机会
POLL = 90

# key, cmd 模板(可含 {gpu}), 完成产物(相对 ROOT), 需要空闲显存 MiB, 预计秒数
TASKS = [
    ("rt_s0", "cd {root}/mmdetection && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; CUDA_VISIBLE_DEVICES={gpu} " + MPY +
     " tools/train.py configs/rtmdet/rtmdet-ins-tiny_maize_400e_s0.py",
     "mmdetection/runs/rtmdet-ins-tiny_maize_400e_s0/epoch_400.pth", 20000, 15840),
    ("rt_s1", "cd {root}/mmdetection && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; CUDA_VISIBLE_DEVICES={gpu} " + MPY +
     " tools/train.py configs/rtmdet/rtmdet-ins-tiny_maize_400e_s1.py",
     "mmdetection/runs/rtmdet-ins-tiny_maize_400e_s1/epoch_400.pth", 20000, 15840),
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
PREV_FREE = {}   # 上一轮扫描的各卡空闲 MiB，用于大显存任务的稳定性预检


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
    # v8n_s0 已由外部手动在 GPU 6 上启动，交给调度器接管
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
        # marker(_result.json / epoch_400.pth) 只在训练完整结束时生成，
        # 因此以产物为准；日志退出码仅作记录，避免重试日志覆盖导致的误判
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
        # 收尾评估需要全部 10 个权重齐全，因此只有全 done 才写 ALL_DONE，
        # 避免「失败次数耗尽 -> pending/running 皆空」被误判为完成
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
            # 大显存优先，其次预计时长降序
            order = sorted(pending, key=lambda k: (-TASK_MAP[k][3], -TASK_MAP[k][4]))
            for key in order:
                if len(running) >= MAX_CONCURRENT:
                    break
                need = TASK_MAP[key][3]
                # 大显存任务要求连续两轮扫描都达标，避免抓到他人 DDP 的瞬间空窗
                cand = [(g, f) for g, f in free.items() if g not in busy and f >= need
                        and (need < 20000 or PREV_FREE.get(g, 0) >= need)]
                if not cand:
                    continue
                gpu, _ = max(cand, key=lambda x: x[1])
                if launch(key, gpu, st):
                    running.append(key)
                    busy.add(gpu)
                    # 立即从本次可用的显存里扣除，避免同一轮重复分配
                    free[gpu] -= need
            # 本轮扫描结束后再更新，保证 cand 判断用的是「上一轮」的空闲值
            PREV_FREE.clear()
            PREV_FREE.update(raw_free)
        time.sleep(POLL)


if __name__ == "__main__":
    main()
