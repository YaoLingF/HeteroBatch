"""Independent sampling/gather CPU quotas with explicit structure preparation.

CPU gather leaves the sampling worker and shares the bounded gather queue with
GPU-ID round trips. Quotas use real OS affinity and native OpenMP copy workers.
Changes apply to newly dispatched task metadata; existing task routes survive.
"""
import math
import os
import threading
import time
import torch
from thesisgnn.runtime.feedback import Runtime as Previous
from thesisgnn.runtime.batch import event, Task
from thesisgnn.runtime.actions import ACTIONS
from thesisgnn.supply.routing import cold_fraction
from thesisgnn.scheduling.configuration import Configuration
from thesisgnn.utils.platform import cpu_ids


class Runtime(Previous):
    def __init__(self, *args, model_kind='sage', backend='native', executor=None, prepare_order='ready', **kwargs):
        self.configuration = Configuration()
        self.model_kind, self.backend, self.executor = model_kind, backend, executor
        if prepare_order not in ('ready','ordered'):
            raise ValueError('Preparation order must be ready or ordered')
        self.prepare_order = prepare_order
        self.prepared_indices = set()
        self.cpu_derived = {}
        self.actual_sample_cores, self.actual_gather_cores = 12, 2
        self.derive_ops = None
        self.direct_ops = None
        self.direct_cache_lock = threading.Lock()
        from thesisgnn.kernels.build import extension
        self.gather_ops = extension('gather')
        if backend == 'guarded':
            kwargs['compute'] = 'owned-gcn'
        if backend in ('fast','sparse','direct') and model_kind != 'gat':
            from thesisgnn.kernels.build import extension
            self.derive_ops = extension('derive')
            if backend == 'direct':
                if kwargs.get('pool_inputs', False):
                    raise ValueError('Direct first layer bypasses the input pool')
                self.direct_ops = extension('direct_aggregate')
        super().__init__(*args, **kwargs)

    def configure(self, configuration):
        if configuration.sample_cores + configuration.gather_cores != 14:
            raise ValueError('Configured helper quota must sum to 14')
        self.configuration = configuration
        self._set_cores(self.available_cpu_cores)

    def _set_cores(self, limit):
        if not 2 <= limit <= 14:
            raise ValueError('Need 2..14 helper CPUs')
        mapping = cpu_ids()
        ng = max(1, min(limit-1, round(limit*self.configuration.gather_cores/14)))
        ns = limit-ng
        with self.cv:
            deadline = time.monotonic()+10
            while len(self.helper_tids) < self.sample_workers+2:
                if self.error:
                    raise RuntimeError(self.error[1]) from self.error[0]
                if time.monotonic() > deadline:
                    raise TimeoutError('Worker initialization')
                self.cv.wait(.01)
            for logical, tid in self.helper_tids.items():
                allowed = {mapping[logical % ns]} if logical < 12 else set(mapping[ns:ns+ng])
                os.sched_setaffinity(tid, allowed)
        self.actual_sample_cores, self.actual_gather_cores = ns, ng
        self.available_cpu_cores = limit

    def _dispatch(self, index, roots, action, generation, epoch):
        alpha, target_rho = ACTIONS[action]
        self.quota += alpha
        mode = 'gpu' if self.quota >= 1 else 'cpu'
        if mode == 'gpu':
            self.quota -= 1
        rho = cold_fraction(alpha, target_rho, mode, self.cold_allocation)
        sampled_epoch = epoch if self.sampling_epoch_override is None else self.sampling_epoch_override
        global_batch = index + getattr(self, 'batch_offset', 0)
        task = Task(index, None, roots, action, generation, mode, rho,
            record=dict(batch=index, action=action, generation=generation, mode=mode,
                global_batch=global_batch,
                rho=rho, target_rho=target_rho,
                sample_seed=(5489+sampled_epoch*104729+global_batch)%2**32,
                dispatch_monotonic=time.monotonic(), dispatch_depth=self.lookahead,
                cores_at_dispatch=self.available_cpu_cores, configuration=self.configuration.record(),
                actual_sample_cores=self.actual_sample_cores, actual_gather_cores=self.actual_gather_cores))
        # Publish only after complete task metadata; workers may dequeue at once.
        with self.cv:
            self.inflight[index] = task
            self.cv.notify_all()
        if mode == 'cpu':
            self.cq.put(task)

    def _take_prepare(self, block=True):
        if self.prepare_order == 'ordered':
            return super()._take_prepare(block)
        with self.cv:
            while not self.stopped:
                # Skip tasks prepared opportunistically while an earlier CPU
                # task was blocked. Training still consumes _get(index) in order.
                while self.next_prepare in self.prepared_indices:
                    self.prepared_indices.remove(self.next_prepare)
                    self.next_prepare += 1
                head = self.inflight.get(self.next_prepare)
                chosen = None
                if head is not None and (head.mode=='gpu' or head.index in self.host):
                    chosen = head
                elif head is not None and self.free_slots.qsize()>self.train_ahead:
                    # Reserve a complete training submission window, not just
                    # one slot. Retirement waits for train_ahead submitted steps;
                    # one reserved slot deadlocks when two consecutive CPU heads
                    # are delayed and later prepared batches occupy the others.
                    # No task is dropped, resampled or updated early.
                    for index, task in sorted(self.inflight.items()):
                        if index>head.index and not task.record.get('prepare_claimed') and (task.mode=='gpu' or index in self.host):
                            chosen = task
                            task.record['prepare_bypassed_head'] = head.index
                            break
                if chosen is not None:
                    self.prepared_indices.add(chosen.index)
                    chosen.record['prepare_claimed'] = True
                    chosen.record['prepare_order'] = self.prepare_order
                    return chosen, self.host.pop(chosen.index,None)
                if not block:
                    return None
                self.cv.wait(.001)
        return None

    def _host_ready(self, task, ids, adjs, positions, cold_ids, cold):
        if self.cache_plan is not None:
            tick = time.monotonic()
            self.cache_plan.observe(task.index, cold_ids)
            task.record['cache_observe_ms'] = (time.monotonic()-tick)*1000
        if self.device_cache is not None:
            cold_ids = cold_ids.pin_memory()
        with self.cv:
            if self.cache_plan is not None:
                self.cold_trace[task.index] = cold_ids
            if self.device_cache is not None:
                self.future_uploads.append((task.index, cold_ids))
            self.host[task.index] = (ids, adjs, positions, cold_ids.numel(), cold)
            self.cv.notify_all()

    def _sample_worker(self, worker):
        self._thread({worker})
        with self.cv:
            self.helper_tids[worker] = threading.get_native_id()
            self.cv.notify_all()
        while True:
            task = self.cq.get()
            if task is None:
                return
            tick, cpu = time.monotonic(), time.thread_time()
            if self.coupling_window:
                global_batch = task.record.get('global_batch', task.index)
                epoch = (task.record['sample_seed']-5489-global_batch)//104729
                key = 5489+epoch*104729+global_batch//self.coupling_window
                ids, adjs, positions, cold_ids = self.keyed.sample_keyed(task.roots, self.fanouts, self.row, self.col, key, self.flag)
                task.record['coupled_seed'] = key
            else:
                ids, adjs, positions, cold_ids = self.native.sample_supply(task.roots, self.fanouts, self.row, self.col,
                    True, True, task.record['sample_seed'], self.flag, 16, 32)
            task.record.update(cpu_sample_ms=(time.monotonic()-tick)*1000,
                cpu_sample_thread_ms=(time.thread_time()-cpu)*1000, cpu_worker=worker,
                coupling_window=self.coupling_window)
            if self.derive_ops is not None and task.record['configuration']['derive'] == 'cpu' and not (self.backend=='direct' and self.model_kind=='sage'):
                tick, cpu_tick = time.monotonic(), time.thread_time()
                chosen = adjs[:1] if self.backend=='direct' else adjs
                derived = [self.derive_ops.derive(row, col, size[1]) for row, col, _, size in chosen]
                task.record['derive_cpu_ms'] = (time.monotonic()-tick)*1000
                task.record['derive_cpu_thread_ms'] = (time.thread_time()-cpu_tick)*1000
                with self.cv:
                    self.cpu_derived[task.index] = derived
            n_cpu = int(math.floor(cold_ids.numel()*task.rho+.5))
            payload = (task, ids.flatten(), adjs, positions, cold_ids)
            if n_cpu:
                self.fq.put(dict(cpu_payload=payload, n_cpu=n_cpu, queued=time.monotonic()))
            else:
                task.record.update(cpu_gather_ms=0., cpu_gather_thread_ms=0.)
                self._host_ready(*payload, None)

    def _gather_worker(self, worker):
        self._thread({12+worker})
        with self.cv:
            self.helper_tids[12+worker] = threading.get_native_id()
            self.cv.notify_all()
        while True:
            item = self.fq.get()
            if item is None:
                return
            threads = max(1, self.actual_gather_cores//2)
            if isinstance(item, dict):
                task, ids, adjs, positions, cold_ids = item['cpu_payload']
                task.record['gather_queue_wait_ms'] = (time.monotonic()-item['queued'])*1000
                tick, cpu = time.monotonic(), time.thread_time()
                cold = self.gather_ops.gather_mlp(self.features.raw, cold_ids[:item['n_cpu']], threads, 16)
                task.record.update(cpu_gather_ms=(time.monotonic()-tick)*1000,
                    cpu_gather_thread_ms=(time.thread_time()-cpu)*1000, native_gather_threads=threads)
                self._host_ready(task, ids, adjs, positions, cold_ids, cold)
                continue
            pack, ids, id_ready, host, stage, positions, metadata_ready = item
            tick = time.monotonic()
            id_ready.synchronize()
            pack.task.record['id_ready_wait_ms'] = (time.monotonic()-tick)*1000
            if pack.task.record.get('async_gpu_cold'):
                n_cpu = int(ids[0])
                if not 0 <= n_cpu < ids.numel():
                    raise RuntimeError('Invalid asynchronous cold count')
                pack.task.record['cpu_cold_rows'] = n_cpu
                if not n_cpu:
                    self._publish(pack)
                    continue
                ids = ids[1:n_cpu+1]
                _, host, stage = pack.task.slot.cold(n_cpu)
                pack.task.refs.extend([host, stage])
                item = (pack, ids, id_ready, host, stage, positions, metadata_ready)
            tick, cpu = time.monotonic(), time.thread_time()
            self.gather_ops.gather_into(self.features.raw, ids, host, threads, 16)
            pack.task.record.update(cpu_gather_ms=(time.monotonic()-tick)*1000,
                cpu_gather_thread_ms=(time.thread_time()-cpu)*1000, native_gather_threads=threads)
            self._finish_cold(item)

    def _direct_supply(self, task, host, ids, roots, blocks):
        if self.backend == 'direct':
            if self.device_cache is not None:
                with self.cv:
                    pending, self.future_uploads = self.future_uploads, []
                left, right = event(), event(); left.record()
                cache = self.device_cache
                cache.upload_refs = [x for x in cache.upload_refs if not x[0].query()]
                for index, cold in pending:
                    uploaded = cold.cuda(non_blocking=True)
                    cache.ops.observe(uploaded, self.features.mapping)
                    done = torch.cuda.Event(); done.record()
                    cache.upload_refs.append((done, cold, uploaded))
                right.record(); task.events['cache_observe'] = left, right
                task.record.update(cache_observed_batches=len(pending),
                    cache_observe_id_bytes=sum(x.numel()*8 for _,x in pending))
            from thesisgnn.runtime.direct_compute import prepare
            return prepare(self, task, host, ids, roots, blocks)
        return super()._direct_supply(task, host, ids, roots, blocks)

    def _finish_cold(self, item):
        if self.backend == 'direct':
            from thesisgnn.runtime.direct_compute import finish
            return finish(self, item)
        return super()._finish_cold(item)

    def _publish(self, pack):
        if self.backend == 'direct':
            # Resolve -> aggregate -> admit must be ordered as a unit across
            # launch threads; all kernels use the same preparation stream.
            with self.direct_cache_lock:
                return self._publish_impl(pack)
        return self._publish_impl(pack)

    def _publish_impl(self, pack):
        if self.backend in ('fast','sparse','direct') and self.model_kind != 'gat':
            from thesisgnn.compute.sparse import graph_tensors
            tick = time.monotonic()
            with self.cv:
                cpu = self.cpu_derived.pop(pack.index, None)
            with torch.cuda.stream(self.prep):
                self.prep.wait_event(pack.ready)
                left, right = event(), event()
                left.record()
                chosen = pack.blocks[:1] if self.backend=='direct' else pack.blocks
                need_degree = not (self.backend=='direct' and self.model_kind=='sage')
                if pack.task.record['configuration']['derive'] == 'cpu' and cpu is None and need_degree:
                    # GPU sample -> CPU derive round trip is deliberately charged.
                    cpu = []
                    for block in chosen:
                        row, col, _ = block.adj_sparse('csc')
                        cpu.append(self.derive_ops.derive(row.cpu(), col.cpu(), block.num_src_nodes()))
                    pack.task.record['derive_d2h_bytes'] = sum((b.num_dst_nodes()+1+b.num_edges())*8 for b in chosen)
                for i, block in enumerate(chosen):
                    row, col, _ = block.adj_sparse('csc')
                    if need_degree:
                        block._thesis_graph = graph_tensors(row, col, block.num_src_nodes(), cpu[i] if cpu is not None else None)
                    else:
                        empty = torch.empty(0, device='cuda')
                        block._thesis_graph = dict(row=row, col=col, source_norm=empty, target_norm=empty)
                right.record()
                pack.task.events['derive_gpu'] = left, right
                pack.ready = right
                if cpu is not None:
                    pack.task.refs.append(cpu)
            pack.task.record['derive_submit_ms'] = (time.monotonic()-tick)*1000
            if self.backend == 'direct':
                from thesisgnn.runtime.direct_compute import aggregate
                aggregate(self, pack)
        return super()._publish(pack)

    def evaluate(self, *args, **kwargs):
        previous = self.backend
        self.prepared_indices.clear()
        if previous == 'direct':
            self.backend = 'native'
        try:
            return super().evaluate(*args, **kwargs)
        finally:
            self.backend = previous

    def run_epoch(self, *args, **kwargs):
        if self.inflight:
            raise RuntimeError('Cannot restart preparation while batches are in flight')
        self.prepared_indices.clear()
        return super().run_epoch(*args, **kwargs)

    def _train(self, pack, model, optimizer):
        if self.executor is not None:
            result = self.executor.step(pack, optimizer)
            if self.pool_inputs:
                self.input_pool.release(pack.task)
            return result
        return super()._train(pack, model, optimizer)

    def _get(self, index):
        pack = super()._get(index)
        with self.cv:
            pack.task.record.update(ready_queue_rows=len(self.ready),
                inflight_queue_rows=len(self.inflight), cpu_ready_queue_rows=len(self.host))
        return pack

    def calibrate_services(self, runs):
        # The legacy calibrator drops 32 startup records; on an eight-batch
        # probe that silently produced an empty calibration. Keep the measured
        # prefix for short diagnostics and the steady tail for longer probes.
        endpoints = {r['action']: r for r in runs}
        priors = {}
        for action, keys in ((0, ('cpu_sample_ms', 'cpu_sample_thread_ms')),
                             (2, ('cpu_gather_ms', 'cpu_gather_thread_ms')),
                             (12, ('gpu_sample_ms', 'gpu_supply_ms', 'train_ms'))):
            records = endpoints[action]['records']
            tail = records[32:] if len(records)>32 else records
            for key in keys:
                values = []
                for row in tail:
                    value = row.get(key, 0.)
                    if key == 'gpu_supply_ms':
                        value += row.get('direct_aggregate_ms', 0.)
                    elif key == 'cpu_sample_ms':
                        value += row.get('derive_cpu_ms', 0.)
                    elif key == 'cpu_sample_thread_ms':
                        value += row.get('derive_cpu_thread_ms', 0.)
                    values.append(value)
                priors[key] = sum(values)/len(values)
        self.priors = priors
        return priors
