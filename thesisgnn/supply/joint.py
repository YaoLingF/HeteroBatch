"""Equal-value-budget C2 reservation on the live C1 feature-cache owner.

Only drained epoch boundaries may change the partition. A zero/small capacity
has no dynamic cache; no zero-set CUDA cache kernel is launched.
"""
import math
import time

import torch

from thesisgnn.supply.elastic import ElasticFeatureCache


def partition_layout(rows, width, dynamic_mib=256.):
    if rows < 0 or width < 1 or not math.isfinite(dynamic_mib) or dynamic_mib < 0:
        raise ValueError('Nonnegative capacity/reservation and a positive width are required')
    dynamic = min(int(rows), int(dynamic_mib * 2**20) // (2 * width)) // 4 * 4
    return int(rows) - dynamic, dynamic


class JointFeatureCache(ElasticFeatureCache):
    def __init__(self, *args, dynamic_mib=256., **kwargs):
        self.requested_dynamic_mib = dynamic_mib
        super().__init__(*args, **kwargs)
        self.description.update(joint_partition=True, dynamic_mib=dynamic_mib,
            policy='frequency-prefix static rows plus an equal-budget dynamic tail')

    def _directory(self, begin, end, resident, runtime):
        for first in range(begin, end, 131072):
            last = min(end, first + 131072)
            ids = self.order[first:last]
            slots = torch.arange(first, last, dtype=torch.int32) if resident else -1
            self.features.cpu_mapping[ids] = slots
            self.features.mapping[ids.cuda()] = slots.cuda() if resident else -1
            if runtime is not None:
                runtime.flag[ids] = resident

    def resize(self, rows=None, gib=None, runtime=None):
        if (rows is None) == (gib is None):
            raise ValueError('Specify exactly one of rows or gib')
        requested = int(rows) if rows is not None else int(gib * 2**30) // (2 * self.width)
        if not 0 <= requested <= self.maximum_rows:
            raise ValueError('Capacity outside the prepared maximum')
        start = time.monotonic()
        if runtime is not None:
            runtime.prepare_cache_boundary()
        old_rows = self.active_rows
        old_static = self.features.static_rows
        # ElasticFeatureCache's delta update assumes the old prefix is resident.
        # Restore only the directory before a capacity change. The superclass
        # then refills every new value from the immutable host mirror.
        if requested != old_rows and old_static < old_rows:
            self._directory(old_static, old_rows, True, runtime)
            self.features.static_rows = old_rows
            self.features.dynamic_rows = 0
        result = super().resize(rows=requested, runtime=runtime)
        static, dynamic = partition_layout(requested, self.width, self.requested_dynamic_mib)
        if requested != old_rows or static != old_static:
            self._directory(static, requested, False, runtime)
        self.features.static_rows, self.features.dynamic_rows = static, dynamic
        self.features.description.update(static_rows=static, dynamic_rows=dynamic,
            dynamic_value_bytes=dynamic * self.width * 2)
        if runtime is not None:
            runtime.reconfigure_device_cache()
        torch.cuda.synchronize()
        assert static + dynamic == requested
        result.update(seconds=time.monotonic() - start, static_rows=static,
            dynamic_rows=dynamic, dynamic_value_bytes=dynamic * self.width * 2,
            dynamic_metadata_bytes=13 * dynamic, dynamic_effective=bool(dynamic))
        return result
