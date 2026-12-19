"""Ordered PPO runtime with CPU row coupling and observed-future cache admission.

GPU sampling retains DGL's independent sampler. CPU/GPU routing is logged; no
claim of identical cross-batch correlation for GPU-produced batches is made.
"""
import math
import os
import threading
import time
import torch
from thesisgnn.runtime.evaluation import Runtime as Base
from thesisgnn.sampling.keyed import extension
from thesisgnn.runtime.batch import event

class Runtime(Base):
    def __init__(self,*args,coupling_window=0,cache_mode='off',compute='native',decision_window=32,pool_inputs=False,cache_backend='cpu',reclaim_private_inputs=False,**kwargs):
        self.coupling_window=coupling_window;self.cache_mode=cache_mode;self.compute=compute
        self.decision_window=decision_window
        self.pool_inputs=pool_inputs;self.training_pack=None
        if reclaim_private_inputs and not pool_inputs:raise ValueError('Private-input reclaim requires the input pool')
        self.reclaim_private_inputs=reclaim_private_inputs
        from thesisgnn.compute.input_pool import InputPool
        self.input_pool=InputPool(args[1].raw.shape[1])
        self.cache_backend=cache_backend;self.device_cache=None;self.future_uploads=[]
        self.cold_trace={};self.cache_plan=None;self.cache_ops=None
        self.cache_plans={};self.cache_cursor=0;self.cache_tid=None
        self.keyed=extension() if coupling_window else None
        if cache_mode!='off' and cache_backend=='cpu':
            from thesisgnn.supply.cache import extension as cache_extension
            features=args[1]
            self.cache_plan=cache_extension('cpu').LookaheadCache(features.raw.shape[0],features.dynamic_rows,features.static_rows)
            self.cache_ops=cache_extension('cuda')
        super().__init__(*args,**kwargs)
        if cache_mode!='off' and cache_backend=='device':
            from thesisgnn.supply.device_cache import DeviceCache
            self.device_cache=DeviceCache(self.features,self.supply,cache_mode);self.supply=self.device_cache
        if self.cache_plan is not None:self._start('cache-plan',self._cache_worker)

    def _cache_worker(self):
        self._thread({13})
        with self.cv:self.cache_tid=threading.get_native_id();self.cv.notify_all()
        while True:
            with self.cv:
                while not self.stopped:
                    task=self.inflight.get(self.cache_cursor)
                    if task is not None and (task.mode=='gpu' or self.cache_cursor in self.cold_trace):break
                    self.cv.wait(.1)
                if self.stopped:return
                index=self.cache_cursor;self.cache_cursor+=1
                cold=self.cold_trace.pop(index,None)
            if cold is None:continue
            tick=time.monotonic()
            plan=self.cache_plan.plan(index,cold,self.cache_mode=='all')
            task.record['cache_plan_ms']=(time.monotonic()-tick)*1000
            with self.cv:self.cache_plans[index]=plan;self.cv.notify_all()

    def _set_cores(self,limit):
        super()._set_cores(limit)
        if self.cache_plan is not None:
            with self.cv:
                while self.cache_tid is None:
                    if self.error:raise RuntimeError(self.error[1]) from self.error[0]
                    self.cv.wait(.01)
            os.sched_setaffinity(self.cache_tid,{13%limit})

    def _sample_worker(self,worker):
        self._thread({worker})
        with self.cv:self.helper_tids[worker]=threading.get_native_id();self.cv.notify_all()
        while True:
            task=self.cq.get()
            if task is None:return
            tick,cpu=time.monotonic(),time.thread_time()
            if self.coupling_window:
                epoch=(task.record['sample_seed']-5489-task.index)//104729
                key=5489+epoch*104729+task.index//self.coupling_window
                ids,adjs,positions,cold_ids=self.keyed.sample_keyed(task.roots,self.fanouts,self.row,self.col,key,self.flag)
                task.record['coupled_seed']=key
            else:
                ids,adjs,positions,cold_ids=self.native.sample_supply(task.roots,self.fanouts,self.row,self.col,
                    True,True,task.record['sample_seed'],self.flag,16,32)
            ids=ids.flatten()
            task.record.update(cpu_sample_ms=(time.monotonic()-tick)*1000,
                cpu_sample_thread_ms=(time.thread_time()-cpu)*1000,cpu_worker=worker,coupling_window=self.coupling_window)
            n_cpu=int(math.floor(cold_ids.numel()*task.rho+.5));tick,cpu=time.monotonic(),time.thread_time()
            cold=self.native.gather_mlp(self.features.raw,cold_ids[:n_cpu],1,16) if n_cpu else None
            task.record.update(cpu_gather_ms=(time.monotonic()-tick)*1000,cpu_gather_thread_ms=(time.thread_time()-cpu)*1000)
            if self.cache_plan is not None:
                tick=time.monotonic();self.cache_plan.observe(task.index,cold_ids)
                task.record['cache_observe_ms']=(time.monotonic()-tick)*1000
            if self.device_cache is not None:cold_ids=cold_ids.pin_memory()
            with self.cv:
                if self.cache_plan is not None:self.cold_trace[task.index]=cold_ids
                if self.device_cache is not None:self.future_uploads.append((task.index,cold_ids))
                self.host[task.index]=(ids,adjs,positions,cold_ids.numel(),cold);self.cv.notify_all()

    def _direct_supply(self,task,host,ids,roots,blocks):
        if self.device_cache is not None:
            with self.cv:pending=self.future_uploads;self.future_uploads=[]
            left,right=event(),event();left.record()
            cache=self.device_cache
            cache.upload_refs=[x for x in cache.upload_refs if not x[0].query()]
            for index,cold in pending:
                uploaded=cold.cuda(non_blocking=True);cache.ops.observe(uploaded,self.features.mapping)
                done=torch.cuda.Event();done.record();cache.upload_refs.append((done,cold,uploaded))
            right.record();task.events['cache_observe']=left,right
            task.record.update(cache_observed_batches=len(pending),cache_observe_id_bytes=sum(x.numel()*8 for _,x in pending))
            cache.current=task
        if self.cache_plan is not None and host is not None:
            tick=time.monotonic()
            with self.cv:
                while task.index not in self.cache_plans:
                    if self.error:raise RuntimeError(self.error[1]) from self.error[0]
                    self.cv.wait(.01)
                evict,admit,slots,hits,bypassed=self.cache_plans.pop(task.index)
            task.record.update(cache_plan_wait_ms=(time.monotonic()-tick)*1000,cache_hits=hits,
                cache_admitted=admit.numel(),cache_evicted=evict.numel(),cache_bypassed=bypassed,
                cache_cpu_gather_redundancy_possible=bool(task.rho))
            left,right=event(),event();left.record()
            eg,ag,sg=[q.cuda(non_blocking=True) for q in (evict,admit,slots)]
            if evict.numel():self.features.mapping[eg]=-1
            self.cache_ops.fill(ag,sg,self.features.mapping,self.features.raw,self.features.cached)
            right.record();task.events['cache_maintenance']=left,right
            task.refs.extend([evict,admit,slots,eg,ag,sg])
        original=task.slot.input
        shared=self.input_pool.acquire(task,ids.numel(),self.prep) if self.pool_inputs else None
        if shared is not None:
            if self.reclaim_private_inputs:
                task.record['private_input_released_bytes']=task.slot.release_private_input()
            task.slot.input=lambda n:shared
        else:task.record['input_pool']=False
        try:super()._direct_supply(task,host,ids,roots,blocks)
        finally:task.slot.input=original

    def _get(self,index):
        pack=super()._get(index);self.training_pack=pack;return pack

    def _publish(self,pack):
        if self.device_cache is not None and hasattr(pack.task,'device_cache_stats'):
            with torch.cuda.stream(self.prep):
                self.prep.wait_event(pack.ready)
                left,right=event(),event();left.record()
                cache=self.device_cache
                if hasattr(pack.task, 'direct_source'):
                    source = pack.task.direct_source
                    cache.ops.admit_raw(pack.ids,self.features.mapping,self.features.raw,source.plan,source.stage,
                        source.n_cpu,self.features.cached,cache.tags,cache.ages,cache.locks,
                        self.features.static_rows,pack.index,self.cache_mode=='all',pack.task.device_cache_stats)
                else:
                    cache.ops.admit(pack.ids,self.features.mapping,pack.x,self.features.cached,cache.tags,cache.ages,
                        cache.locks,self.features.static_rows,pack.index,self.cache_mode=='all',pack.task.device_cache_stats)
                right.record();pack.ready=right;pack.task.events['cache_admit']=left,right
        if self.compute=='owned-gcn':
            from thesisgnn.compute.owned_gcn import grant
            grant(pack.x)
        return super()._publish(pack)

    def clear_cache(self):
        if self.device_cache is not None:
            if self.inflight or self.ready or self.host or self.future_uploads:raise RuntimeError('Cache clear while work is pending')
            self.device_cache.clear();torch.cuda.synchronize()
        if self.cache_plan is None:return
        if self.inflight or self.host or self.ready or self.cold_trace or self.cache_plans:raise RuntimeError('Clear only at retired epoch boundary')
        ids=self.cache_plan.reset()
        if ids.numel():self.features.mapping[ids.cuda()]=-1
        torch.cuda.synchronize()
        with self.cv:self.cache_cursor=0;self.cv.notify_all()

    def run_epoch(self,*args,**kwargs):
        torch.cuda.reset_peak_memory_stats()
        t=time.monotonic();self.clear_cache()
        if self.pool_inputs:self.input_pool.reset()
        cost=time.monotonic()-t
        reset_peak=torch.cuda.max_memory_allocated()
        kwargs.setdefault('window',self.decision_window)
        import thesisgnn.runtime.base as base_module
        old=base_module.core_limit
        def limit(profile,completed,episode=0):
            if profile=='c1-training':
                if episode%4<3:return (14,2,6)[episode%4]
                return (2,14,6,14)[(completed//128)%4]
            if profile=='c1-validation':return (6,14,2,14)[(completed//128)%4]
            if profile=='c1-transfer':
                for end,n in ((128,10),(384,3),(512,14),(640,5)):
                    if completed<end:return n
                return 10
            return old(profile,completed,episode)
        base_module.core_limit=limit
        optimizer=args[1] if len(args)>1 else kwargs['optimizer']
        had_step='step' in optimizer.__dict__
        original_step=optimizer.step
        def step(*values,**named):
            output=original_step(*values,**named)
            if self.pool_inputs:self.input_pool.release(self.training_pack.task)
            return output
        if self.pool_inputs:optimizer.step=step
        try:result=super().run_epoch(*args,**kwargs)
        finally:
            base_module.core_limit=old
            if self.pool_inputs:
                if had_step:optimizer.step=original_step
                else:del optimizer.__dict__['step']
        collect=time.monotonic()
        if self.device_cache is not None:self.device_cache.collect()
        collect=time.monotonic()-collect
        reference=args[5] if len(args)>5 else kwargs['reference']
        result['windows'][0]['seconds']+=cost
        result['windows'][-1]['seconds']+=collect
        for w in (result['windows'][0],result['windows'][-1]):
            w['reward']=-w['seconds']/w['completed']/reference
        result.update(cache_reset_seconds=cost,cache_stats_seconds=collect,seconds=result['seconds']+cost+collect,start_monotonic=t,
            coupling_scope='CPU rows only; GPU DGL sampling independent',coupling_window=self.coupling_window,cache_mode=self.cache_mode,
            cache_backend=self.cache_backend,end_monotonic=time.monotonic(),
            gpu_peak_allocated=max(reset_peak,result['gpu_peak_allocated']))
        return result

    def evaluate(self,*args,**kwargs):
        # Common independent evaluator regardless of training sampler policy.
        self.clear_cache();previous=self.coupling_window;self.coupling_window=0
        previous_pool=self.pool_inputs;self.pool_inputs=False
        try:return super().evaluate(*args,**kwargs)
        finally:self.coupling_window=previous;self.pool_inputs=previous_pool
