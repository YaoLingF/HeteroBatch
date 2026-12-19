"""Serialize task-owned preprocessing and measured GPU jobs on this machine."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from thesisgnn.paths import lock_state


@contextmanager
def exclusive_resources(task):
    state = lock_state()
    state.mkdir(parents=True, exist_ok=True)
    with (state / "training-resources.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        owner = state / "resource-owner.json"
        # Python can release the lock before its CUDA context is destroyed.
        # Keep admission locked until earlier compute processes have exited.
        waited = []
        while True:
            try:
                query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, check=True, timeout=5)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                time.sleep(.5)
                continue
            pids = [int(line.strip()) for line in query.stdout.splitlines() if line.strip().isdigit()]
            busy = [pid for pid in pids if pid != os.getpid()]
            if not busy:
                break
            waited.append({"time":time.time(),"gpu_pids":busy})
            owner.write_text(json.dumps({"pid":os.getpid(),"task":task,
                "status":"waiting-for-CUDA-context-release","gpu_pids":busy},indent=2))
            time.sleep(.25)
        owner.write_text(json.dumps({"pid": os.getpid(), "task": task,
                                     "started_at": time.time()}, indent=2))
        if waited:
            with (state / "gpu-admission-waits.jsonl").open("a") as out:
                out.write(json.dumps({"pid":os.getpid(),"task":task,"observations":waited})+"\n")
        try:
            yield
        finally:
            owner.write_text(json.dumps({"status": "idle", "released_at": time.time()}))
            fcntl.flock(handle, fcntl.LOCK_UN)
