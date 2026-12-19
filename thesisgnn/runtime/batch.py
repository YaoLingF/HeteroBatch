"""Ordered two-slot runtime with independently routed sampling and cold supply.

No task drops, fanout changes, approximate features, or configuration-boundary drains.
Device event spans include contention/launch gaps; they are not isolated kernel time.
"""
from dataclasses import dataclass, field
import math
import os
import queue
import threading
import time

import dgl
import torch

from thesisgnn.data.dataset import FeatureStore


def event():
    return torch.cuda.Event(enable_timing=True)


class JointFeatures(FeatureStore):
    def __init__(self, data, gib):
        label_bytes = data.y.numel() * data.y.element_size()
        if gib * 2**30 <= label_bytes:
            raise ValueError('Cache budget must include the GPU labels')
        super().__init__(data, (gib * 2**30 - label_bytes) / 2**30)
        self.cpu_mapping = self.mapping.cpu()
        self.description.update(total_content_budget_gib=gib,
            content_bytes=self.cached.numel()*2+label_bytes,
            cpu_map_bytes=self.cpu_mapping.numel()*4)


class Slot:
    def __init__(self, width):
        self.width, self.capacity, self.cold_capacity = width, 0, 0
        self.x = self.ids = self.host = self.stage = None

    def input(self, n):
        # Reallocation occurs only after this slot's preceding training retires.
        if n > self.capacity:
            self.capacity = ((n + 16383) // 16384) * 16384
            self.x = torch.empty((self.capacity, self.width), device='cuda', dtype=torch.float32)
        return self.x[:n]

    def release_private_input(self):
        """Drop the idle private allocation when this lease uses the pool.

        Call only after acquiring this slot from free_slots and before this
        lease's first fill. The old lease has retired. Other tensor views, if
        still referenced by Python/autograd, keep their own storage alive;
        this method never frees a live tensor's underlying allocation.
        """
        size=0 if self.x is None else self.x.numel()*self.x.element_size()
        self.x=None;self.capacity=0
        return size

    def cold(self, n):
        if n > self.cold_capacity:
            self.cold_capacity = ((n + 8191) // 8192) * 8192
            self.ids = torch.empty(self.cold_capacity, dtype=torch.int64, pin_memory=True)
            self.host = torch.empty((self.cold_capacity,self.width),dtype=torch.float16,pin_memory=True)
            self.stage = torch.empty((self.cold_capacity,self.width),dtype=torch.float16,device='cuda')
        return self.ids[:n],self.host[:n],self.stage[:n]


@dataclass
class Task:
    index: int
    slot: Slot
    roots: object
    action: int
    generation: int
    mode: str
    rho: float
    record: dict = field(default_factory=dict)
    events: dict = field(default_factory=dict)
    refs: list = field(default_factory=list)


@dataclass
class BatchPack:
    index: int
    blocks: object
    x: object
    y: object
    ready: object
    task: Task
    ids: object


STATE_NAMES = ('cpu_sample_ms','cpu_gather_ms','gpu_sample_ms','topology_ms',
    'gpu_supply_ms','id_d2h_ms','cold_h2d_ms','train_ms','host_input_wait_ms',
    'device_input_wait_ms','input_nodes','sampled_edges','cold_rows','cpu_cold_rows',
    'ready_tasks','inflight_tasks','inflight_cpu','inflight_gpu','old_action_tasks',
    'previous_alpha','previous_rho','cpu_util','gpu_util','gpu_free_fraction',
    'gpu_reserved_fraction','last_batch_seconds')

