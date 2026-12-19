"""Retain ordered execution; change only the admission horizon for new tasks."""
import random
import math
import time
import os
from thesisgnn.runtime.pipeline import Runtime as Base

EXTRA=('dispatch_depth','completed_gpu_fraction','completed_old_fraction',
       'cpu_service_cv','gpu_service_cv','last_window_ratio','core_change',
       'remaining_windows')
COUNT_NAMES=('inflight_tasks','inflight_cpu','inflight_gpu','old_action_tasks',
             'old_generation_tasks','cpu_ready_tasks')

def resource_limit(profile,completed,episode):
    w=completed//128
    if profile=='train':
        if episode%3==0:return 14
        # Persistent changes: history can be useful, future draws stay hidden.
        rng=random.Random(20261107+episode*1009+(w//2)*9176)
        return rng.choice((2,4,6,10,14))
    phases={'dev':(4,4,14,3,3,10,14,6,6,14),
            'held-a':(10,10,2,2,6,14,14,4,4,12),
            'held-b':(3,8,8,14,5,5,2,12,12,14)}
    if profile in phases:return phases[profile][w%len(phases[profile])]
    return None

class Runtime(Base):
    def __init__(self,*args,**kwargs):
        kwargs.update(lookahead=32,state_contract='service',decision_window=128)
        self.previous_cores=14
        super().__init__(*args,**kwargs)
        self.state_names=tuple(self.state_names)+EXTRA

    @staticmethod
    def _thread(cpus):
        import torch
        import dgl
        from thesisgnn.utils.platform import cpu_ids
        mapping=cpu_ids()
        os.sched_setaffinity(0,{mapping[i] for i in cpus})
        torch.get_num_threads();torch.empty(1).add_(1);dgl.utils.set_num_threads(1)

    def _set_cores(self,limit):
        from thesisgnn.utils.platform import cpu_ids
        mapping=cpu_ids()
        with self.cv:
            deadline=time.monotonic()+10
            while len(self.helper_tids)<self.sample_workers+2:
                if self.error:raise RuntimeError(self.error[1]) from self.error[0]
                if time.monotonic()>deadline:raise TimeoutError('Worker initialization')
                self.cv.wait(.01)
            for logical,tid in self.helper_tids.items():os.sched_setaffinity(tid,{mapping[logical%limit]})
        self.available_cpu_cores=limit

    def set_depth(self,q):
        if q not in (8,16,32):raise ValueError('Invalid admission horizon')
        # Queue capacity stays at 32. Existing tasks are never revoked.
        self.lookahead=q

    def _dispatch(self,index,roots,action,generation,epoch):
        super()._dispatch(index,roots,action,generation,epoch)
        self.inflight[index].record.update(dispatch_depth=self.lookahead,
            cores_at_dispatch=self.available_cpu_cores)

    def observation(self,previous,records):
        state,obs=super().observation(previous,records)
        ix={n:i for i,n in enumerate(self.state_names)}
        for n in COUNT_NAMES:state[ix[n]]=obs['values'][n]/32.
        def cv(key):
            xs=[r[key] for r in records if key in r]
            if len(xs)<2:return 0.
            m=sum(xs)/len(xs)
            return min(4.,math.sqrt(sum((x-m)**2 for x in xs)/len(xs))/max(m,1e-6))
        gpu=(obs['values'].get('train_ms',0)+obs['values'].get('gpu_supply_ms',0))/1000
        values=dict(dispatch_depth=self.lookahead/32.,
            completed_gpu_fraction=sum(r['mode']=='gpu' for r in records)/max(1,len(records)),
            completed_old_fraction=sum(r['generation']<self.generation-1 for r in records)/max(1,len(records)),
            cpu_service_cv=cv('cpu_sample_thread_ms'),gpu_service_cv=cv('gpu_sample_ms'),
            last_window_ratio=min(8.,self.ema.get('last_batch_seconds',0)/max(gpu,.0001)),
            core_change=(self.available_cpu_cores-self.previous_cores)/14.,
            remaining_windows=min(16.,self.epoch_batches*(1-obs['values']['epoch_progress'])/128)/16.)
        for n,v in values.items():state[ix[n]]=v
        obs['values'].update(values);self.previous_cores=self.available_cpu_cores
        return state,obs

    def run_epoch(self,*args,**kwargs):
        import thesisgnn.runtime.base as module
        original=module.core_limit
        def limit(profile,completed,episode=0):
            n=resource_limit(profile,completed,episode)
            return original(profile,completed,episode) if n is None else n
        module.core_limit=limit
        try:row=super().run_epoch(*args,**kwargs)
        finally:module.core_limit=original
        for generation,w in enumerate(row['windows']):
            rs=row['records'][w['first_batch']:w['last_batch']+1]
            w['effect_target']=[sum(r['mode']=='gpu' for r in rs)/len(rs),
                sum(r['generation']<generation for r in rs)/len(rs)]
            w['dispatch_depth']=w['policy'].get('depth',32)
            w['actual_gpu_fraction']=w['effect_target'][0]
            w['previous_generation_completions']=sum(r['generation']<generation for r in rs)
        return row
