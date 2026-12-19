"""External process CPU accounting and NVML, with monotonic timestamps."""
import ctypes
import json
import os
from pathlib import Path
import time


class Util(ctypes.Structure):
    _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]


class Memory(ctypes.Structure):
    _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]


class Monitor:
    def __init__(self, pid, cpu_budget, include_children=False):
        self.pid, self.budget = pid, cpu_budget
        self.include_children = include_children
        self.tree_seen, self.tree_cpu = {}, 0.
        if include_children:
            import psutil
            self.psutil = psutil
            self.process = psutil.Process(pid)
        self.hz = os.sysconf('SC_CLK_TCK')
        self.lib = ctypes.CDLL('libnvidia-ml.so.1')
        self.check(self.lib.nvmlInit_v2())
        self.handle = ctypes.c_void_p()
        self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle)))
        self.previous = None

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError('NVML returned %d' % code)

    def read(self):
        now = time.monotonic()
        try:
            raw = Path('/proc/%d/stat' % self.pid).read_text().rsplit(')', 1)[1].split()
            cpu = (int(raw[11]) + int(raw[12])) / self.hz
            rss = int(raw[21]) * os.sysconf('SC_PAGE_SIZE')
        except (FileNotFoundError, ProcessLookupError):
            return None
        if self.include_children:
            # Parent CPU times exclude child worker processes. Retain observed
            # counters after worker exit so process turnover cannot create a
            # negative utilization spike. Very short-lived workers between
            # samples can be missed; epoch-level accounting remains separate.
            try:
                processes = [self.process] + self.process.children(recursive=True)
            except self.psutil.NoSuchProcess:
                return None
            for process in processes:
                try:
                    key = process.pid, process.create_time()
                    value = process.cpu_times()
                    current = value.user + value.system
                    self.tree_cpu += max(0., current-self.tree_seen.get(key, 0.))
                    self.tree_seen[key] = current
                except (self.psutil.NoSuchProcess, self.psutil.AccessDenied):
                    continue
            cpu = self.tree_cpu
        util, memory = Util(), Memory()
        self.check(self.lib.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(util)))
        self.check(self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(memory)))
        tx, rx, power = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
        tx_status = self.lib.nvmlDeviceGetPcieThroughput(self.handle, 0, ctypes.byref(tx))
        rx_status = self.lib.nvmlDeviceGetPcieThroughput(self.handle, 1, ctypes.byref(rx))
        power_status = self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(power))
        cores = None if self.previous is None else (cpu - self.previous[1]) / (now - self.previous[0])
        self.previous = now, cpu
        cgstat = dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())
        return dict(monotonic=now, wall_time=time.time(), process_cpu_cores=cores,
                    cpu_scope='process tree sampled, including worker processes' if self.include_children else 'process including all threads',
                    process_cpu_budget_pct=None if cores is None else 100 * cores / self.budget,
                    gpu_util_pct=util.gpu, gpu_memory_active_pct=util.memory, gpu_used_bytes=memory.used,
                    gpu_total_bytes=memory.total,
                    gpu_power_w=power.value / 1000 if power_status == 0 else None,
                    pcie_tx_kb_s=tx.value if tx_status == 0 else None,
                    pcie_rx_kb_s=rx.value if rx_status == 0 else None,
                    pcie_tx_status=tx_status, pcie_rx_status=rx_status,
                    pcie_measurement='NVML sampled throughput in API KB/s; not cumulative bytes or PCIe utilization percent',
                    process_rss_bytes=rss,
                    cgroup_memory_bytes=int(Path('/sys/fs/cgroup/memory.current').read_text()),
                    cgroup_cpu_usage_usec=int(cgstat['usage_usec']),
                    cgroup_throttled_usec=int(cgstat.get('throttled_usec', 0)))

    def close(self):
        self.lib.nvmlShutdown()
