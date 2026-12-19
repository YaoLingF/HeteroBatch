"""Experimental SAGE phase separation without moving legacy DGL operations.

Only our immutable-feature first aggregate uses the auxiliary CUDA stream.
One bounded successor can be prepared before model submission, so its metadata
is not necessarily queued behind the current model on legacy stream zero.
This runtime is qualified separately; legacy/default execution is unchanged.
"""
import time
import torch

from thesisgnn.runtime.shared import Runtime as Previous
from thesisgnn.runtime.batch import event

MODES = ('reference', 'ahead', 'aux', 'ahead-aux')


class Runtime(Previous):
    def __init__(self, *args, stage_mode='reference', trace_stage_events=False, **kwargs):
        if stage_mode not in MODES:
            raise ValueError('Unknown experimental preparation stage mode')
        if kwargs.get('model_kind') != 'sage' or kwargs.get('backend') != 'direct':
            raise ValueError('Phase prototype currently requires direct GraphSAGE')
        if kwargs.get('cache_mode', 'off') != 'off' or kwargs.get('pool_inputs', False):
            raise ValueError('Phase prototype holds C2 and the input pool disabled')
        if kwargs.get('gpu_dispatch', 'main') != 'main' or kwargs.get('executor') is not None:
            raise ValueError('Phase prototype requires the original main launcher and ordinary model execution')
        self.stage_mode = stage_mode
        self.prepare_one_ahead = stage_mode in ('ahead', 'ahead-aux')
        self.aggregate_stream = None
        self.trace_stage_events = trace_stage_events
        self.stage_anchor = None
        self.stage_rows = []
        self.stage_prepared_count = 0
        super().__init__(*args, **kwargs)
        if stage_mode in ('aux', 'ahead-aux'):
            self.aggregate_stream = torch.cuda.Stream(device=self.features.cached.device)

    def prepare_successor(self, pack):
        """Never block for a slot or await an unready CPU head before training."""
        started = time.monotonic()
        successor = -1
        if self.prepare_one_ahead and not self.free_slots.empty():
            item = self._take_prepare(block=False)
            if item is not None:
                if item[0].index <= pack.index:
                    raise RuntimeError('Ahead preparation must not repeat a consumed batch')
                successor = item[0].index
                self._prepare(item)
                self.stage_prepared_count += 1
        pack.task.record.update(stage_mode=self.stage_mode,
            ahead_prepared_index=successor, ahead_prepare_host_ms=(time.monotonic()-started)*1000)

    def record_stage_events(self, pack, train_left, train_right):
        """CUDA event envelopes, not kernel concurrency or hidden wall time."""
        if not self.trace_stage_events:
            return
        aggregate_left, aggregate_right = pack.task.events['direct_aggregate']
        offset = self.stage_anchor.elapsed_time
        row = dict(batch=pack.index, aggregate_start_ms=offset(aggregate_left),
            aggregate_end_ms=offset(aggregate_right), train_start_ms=offset(train_left),
            train_end_ms=offset(train_right))
        if row['aggregate_end_ms'] > row['train_start_ms'] + .001:
            raise RuntimeError('The model started before its aggregate-ready event')
        self.stage_rows.append(row)

    def controlled_epoch(self, *args, **kwargs):
        self.stage_rows = []; self.stage_prepared_count = 0
        if self.trace_stage_events:
            self.stage_anchor = event(); self.stage_anchor.record()
        result = super().controlled_epoch(*args, **kwargs)
        result.update(stage_mode=self.stage_mode, ahead_prepared_batches=self.stage_prepared_count,
            auxiliary_aggregate_stream=self.aggregate_stream is not None,
            legacy_preparation_stream=int(self.prep.cuda_stream),
            aggregate_stream=int((self.aggregate_stream or self.prep).cuda_stream),
            stage_event_tracing=self.trace_stage_events)
        if self.trace_stage_events:
            if len(self.stage_rows) != result['batches']:
                raise RuntimeError('Missing retired event pairs')
            # Both categories are internally ordered; intersect their envelopes.
            aggregates = sorted(self.stage_rows, key=lambda r:r['aggregate_start_ms'])
            trains = sorted(self.stage_rows, key=lambda r:r['train_start_ms'])
            overlap = 0.; j = 0
            for row in aggregates:
                while j < len(trains) and trains[j]['train_end_ms'] <= row['aggregate_start_ms']:
                    j += 1
                k = j
                while k < len(trains) and trains[k]['train_start_ms'] < row['aggregate_end_ms']:
                    other = trains[k]
                    duration = max(0., min(row['aggregate_end_ms'],other['train_end_ms'])-
                                   max(row['aggregate_start_ms'],other['train_start_ms']))
                    if other['batch'] != row['batch']: overlap += duration
                    k += 1
            result.update(stage_event_rows=self.stage_rows,
                cross_batch_aggregate_model_envelope_overlap_ms=overlap,
                stage_trace_scope='Event-envelope intersections include contention and launch gaps, not simultaneous-kernel proof or counterfactual speedup')
        # The parent stops before these candidate-specific records are formed.
        # Keep their actual cost, including diagnostic trace processing, inside
        # the epoch and its final bookkeeping partition rather than hiding it.
        end = time.monotonic()
        extra = end - result['end_monotonic']
        for name in ('seconds', 'runtime_seconds', 'final_bookkeeping_seconds'):
            result[name] += extra
        result.update(end_monotonic=end, stage_postprocessing_seconds=extra)
        return result

    def segment(self, *args, **kwargs):
        raise NotImplementedError('Use controlled_epoch for this separately qualified prototype')

    def run_epoch(self, *args, **kwargs):
        raise NotImplementedError('Use controlled_epoch for this separately qualified prototype')
