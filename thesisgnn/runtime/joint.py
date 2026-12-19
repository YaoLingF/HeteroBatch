"""Current C1 + C2 + model-specific C3, without altering legacy defaults."""
import time

import torch

from thesisgnn.runtime.shared import Runtime as SharedRuntime
from thesisgnn.supply.device_cache import DeviceCache


class Runtime(SharedRuntime):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('coupling_window', 16)
        kwargs.setdefault('cache_mode', 'future')
        kwargs['cache_backend'] = 'device'
        super().__init__(*args, **kwargs)
        self.original_supply = self.device_cache.original if self.device_cache is not None else self.supply
        self.reconfigure_device_cache()

    def prepare_cache_boundary(self):
        if self.inflight or self.ready or self.host or self.future_uploads:
            raise RuntimeError('Joint cache repartition requires fully retired work')
        if self.device_cache is not None:
            self.device_cache.collect()
            self.clear_cache()
        if self.pool_inputs:
            self.input_pool.reset()

    def reconfigure_device_cache(self):
        if self.inflight or self.ready or self.host or self.future_uploads:
            raise RuntimeError('Cannot replace a cache directory with live readers')
        rows = self.features.dynamic_rows
        if rows:
            if self.device_cache is None or self.device_cache.tags.numel() != rows:
                self.device_cache = DeviceCache(self.features, self.original_supply, self.cache_mode)
            self.supply = self.device_cache
        else:
            self.supply = self.original_supply
            self.device_cache = None

    def controlled_epoch(self, *args, **kwargs):
        model = args[0] if args else kwargs['model']
        normalizer_before = getattr(model, 'normalizer_invocations', 0)
        result = super().controlled_epoch(*args, **kwargs)
        if self.device_cache is not None:
            self.device_cache.collect()
            # Catch unmatched registrations before any next-generation map edit.
            self.clear_cache()
        end = time.monotonic()
        overhead = end - result['end_monotonic']
        records = result['records']
        result.update(seconds=result['seconds'] + overhead,
            runtime_seconds=result['runtime_seconds'] + overhead,
            final_bookkeeping_seconds=result['final_bookkeeping_seconds'] + overhead,
            end_monotonic=end, joint_finalize_seconds=overhead,
            coupling_window=self.coupling_window, cache_mode=self.cache_mode,
            dynamic_rows=self.features.dynamic_rows, static_rows=self.features.static_rows,
            dynamic_metadata_bytes=13 * self.features.dynamic_rows,
            gpu_peak_allocated=torch.cuda.max_memory_allocated(),
            gpu_peak_reserved=torch.cuda.max_memory_reserved(),
            cache_statistics={key:sum(r.get(key, 0) for r in records)
                for key in ('cache_hits', 'cache_uva_misses', 'cache_admitted', 'cache_observe_id_bytes')},
            input_pool_batches=sum(bool(r.get('input_pool')) for r in records),
            private_reclaim_events=sum(r.get('private_input_released_bytes', 0) > 0 for r in records),
            private_reclaimed_bytes=sum(r.get('private_input_released_bytes', 0) for r in records))
        if hasattr(model, 'normalizer_invocations'):
            result['normalizer_invocations'] = model.normalizer_invocations - normalizer_before
            assert result['normalizer_invocations'] == 3 * result['batches']
        return result

    def evaluate(self, *args, **kwargs):
        self.prepare_cache_boundary()
        previous = self.device_cache, self.supply, self.coupling_window, self.pool_inputs
        self.device_cache = None
        self.supply = self.original_supply
        self.coupling_window = 1
        self.pool_inputs = False
        try:
            result = super().evaluate(*args, **kwargs)
            result['joint_validation'] = 'native model, W1, no dynamic cache or donated input'
            return result
        finally:
            self.device_cache, self.supply, self.coupling_window, self.pool_inputs = previous
