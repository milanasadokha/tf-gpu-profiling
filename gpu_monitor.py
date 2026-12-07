"""Prosty sampler wykorzystania GPU przez nvidia-smi (wątek w tle)."""
import shutil
import subprocess
import threading
import time

QUERY = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,name",
         "--format=csv,noheader,nounits"]


class GpuSampler(threading.Thread):
    def __init__(self, interval=0.2):
        super().__init__(daemon=True)
        self.interval = interval
        self.available = shutil.which("nvidia-smi") is not None
        self.samples = []  # (timestamp, util %, mem MiB)
        self.gpu_name = None
        self._stop_evt = threading.Event()

    def run(self):
        if not self.available:
            return
        while not self._stop_evt.is_set():
            try:
                out = subprocess.run(QUERY, capture_output=True, text=True, timeout=2).stdout
                util, mem, name = [s.strip() for s in out.splitlines()[0].split(",", 2)]
                self.gpu_name = name
                self.samples.append((time.time(), float(util), float(mem)))
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self):
        self._stop_evt.set()

    def summary(self, since=0.0):
        s = [x for x in self.samples if x[0] >= since]
        if not s:
            return {"gpu_util_mean": None, "gpu_mem_max_mb": None}
        return {"gpu_util_mean": round(sum(x[1] for x in s) / len(s), 1),
                "gpu_mem_max_mb": max(x[2] for x in s)}
