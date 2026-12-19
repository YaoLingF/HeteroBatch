"""Physically resize an exact frequency-prefix feature cache at drained boundaries.

The pinned host mirror is a data-preparation allocation, not policy pretraining.
Its size and construction cost are reported. Resizing never slices a larger GPU
storage while claiming the unused suffix has been returned to the allocator.
"""
import gc
import hashlib
import time
from types import SimpleNamespace

import numpy as np
import torch


class ElasticFeatureCache:
    def __init__(self, features, reserve_unavailable=False, prepared_mirror=None, started=None):
        if getattr(features, 'dynamic_rows', 0):
            raise ValueError('C1 capacity experiments keep C2 admission disabled')
        self.features=features
        self.width=features.raw.shape[1]
        self.active_rows=features.cached.shape[0]
        self.reserve_unavailable=reserve_unavailable
        self.ballast=None
        self.generation=0
        start=time.monotonic() if started is None else started
        if prepared_mirror is None:
            # Invert an already-built experimental static map in linear time.
            mapping=features.cpu_mapping.numpy();ids=np.flatnonzero(mapping>=0)
            order=np.empty(self.active_rows,dtype=np.int64);order[mapping[ids]]=ids
            self.order=torch.from_numpy(order)
            self.mirror=torch.empty(features.cached.shape,dtype=torch.float16,pin_memory=True)
            self.mirror.copy_(features.cached,non_blocking=True)
        else:self.order,self.mirror=prepared_mirror
        self.maximum_rows=self.mirror.shape[0]
        if reserve_unavailable and self.maximum_rows>self.active_rows:
            self.ballast=torch.empty((self.maximum_rows-self.active_rows)*self.width*2,dtype=torch.uint8,device='cuda')
        torch.cuda.synchronize()
        self.description=dict(maximum_feature_bytes=self.maximum_rows*self.width*2,
            host_mirror_bytes=self.mirror.numel()*self.mirror.element_size(),
            host_order_bytes=self.order.numel()*self.order.element_size(),
            construction_seconds=time.monotonic()-start,
            capacity_scope='feature values only; labels, mappings and fixed adjacency separate',
            policy='unchanged frequency-prefix membership; exact FP16 values')

    @classmethod
    def from_dataset(cls,data,ceiling_gib,adjacency_gib=2.,reserve_unavailable=False):
        """Build the mirror directly on host; GPU feature allocation starts at zero.

        The ceiling is a known reservation limit, not the maximum of an unseen
        future resource trace. No temporary ceiling-sized GPU feature cache is
        needed when the first live capacity is smaller.
        """
        from thesisgnn.sampling.gpu import build_adjacency_cache
        start=time.monotonic();phase_start=start;phases={}
        def mark(name):
            nonlocal phase_start
            now=time.monotonic();phases[name]=now-phase_start;phase_start=now
        rows=min(data.n,int(ceiling_gib*2**30)//(data.width*2))
        order=np.argsort(-data.arrays['nfeat_counts'],kind='stable')[:rows].copy()
        mark('rank_prefix')
        mirror=torch.empty((rows,data.width),dtype=torch.float16,pin_memory=True)
        mark('mirror_allocation')
        for first in range(0,rows,131072):
            end=min(rows,first+131072)
            mirror[first:end].copy_(torch.from_numpy(data.arrays['x'][order[first:end]]))
        mark('mirror_fill')
        adjacency,adj_bytes,adj_nodes=build_adjacency_cache(data,adjacency_gib)
        mark('adjacency_cache')
        cpu_mapping=torch.full((data.n,),-1,dtype=torch.int32)
        label_bytes=data.y.numel()*data.y.element_size()
        features=SimpleNamespace(raw=data.x,cpu_mapping=cpu_mapping,mapping=cpu_mapping.cuda(),
            cached=torch.empty((0,data.width),dtype=torch.float16,device='cuda'),
            labels=data.y.reshape(-1).cuda(),adj_cache=adjacency,static_rows=0,dynamic_rows=0,
            description=dict(rows=0,value_bytes=0,map_bytes=data.n*4,label_bytes=label_bytes,
                adjacency_cache_bytes=adj_bytes,adjacency_cache_nodes=adj_nodes,content_bytes=label_bytes+adj_bytes,
                ranked_prefix_sha256=hashlib.sha256(order.tobytes()).hexdigest()))
        mark('directory_labels_and_metadata')
        result=cls(features,reserve_unavailable,(torch.from_numpy(order),mirror),start)
        mark('final_storage_and_sync')
        result.description.update(construction_seconds=phase_start-start,
            preparation_phases=phases,
            preparation_phase_contract='Nested routine wall times, including any allocation/load/synchronization; not a sum of independent kernel service times.')
        return result

    def resize(self, rows=None, gib=None, runtime=None):
        if (rows is None)==(gib is None):
            raise ValueError('Specify exactly one of rows or gib')
        if gib is not None:rows=int(gib*2**30)//(2*self.width)
        rows=int(rows)
        if not 0<=rows<=self.maximum_rows:raise ValueError('Capacity outside prepared maximum')
        if runtime is not None:
            if runtime.features is not self.features:raise ValueError('Wrong feature owner')
            if runtime.inflight or runtime.ready or runtime.host:
                raise RuntimeError('A feature-cache generation can change only after draining readers')
        start=time.monotonic();torch.cuda.synchronize()
        if runtime is not None and hasattr(runtime,'training_pack'):
            runtime.training_pack=None  # the retired last pack is not a reader
        old_rows=self.active_rows
        if rows==old_rows:
            return dict(changed=False,seconds=time.monotonic()-start,generation=self.generation,
                feature_bytes=rows*self.width*2,exact_storage_bytes=self.features.cached.untyped_storage().nbytes(),
                copied_feature_bytes=0,membership_rows_changed=0,
                ballast_bytes=0 if self.ballast is None else self.ballast.numel())
        allocated_before=torch.cuda.memory_allocated()
        # Release both old objects before either replacement is allocated.
        # This keeps transient allocation below old_cache+new_cache peaks.
        self.features.cached=None
        self.ballast=None
        gc.collect();torch.cuda.empty_cache()
        self.features.cached=torch.empty((rows,self.width),dtype=torch.float16,device='cuda')
        if rows:self.features.cached.copy_(self.mirror[:rows],non_blocking=True)
        # Membership changes only for the difference of the two prefixes.
        lo,hi=sorted((rows,old_rows))
        for start_row in range(lo,hi,131072):
            end=min(hi,start_row+131072);ids=self.order[start_row:end]
            if rows>old_rows:
                slots=torch.arange(start_row,end,dtype=torch.int32)
                self.features.cpu_mapping[ids]=slots
                self.features.mapping[ids.cuda()]=slots.cuda()
            else:
                self.features.cpu_mapping[ids]=-1
                self.features.mapping[ids.cuda()]=-1
            if runtime is not None:runtime.flag[ids]=rows>old_rows
        if self.reserve_unavailable:
            # Controlled co-tenant memory reservation; no co-tenant compute or
            # bandwidth interference is claimed by this experiment.
            self.ballast=torch.empty((self.maximum_rows-rows)*self.width*2,dtype=torch.uint8,device='cuda')
        torch.cuda.synchronize()
        self.active_rows=rows;self.generation+=1
        self.features.static_rows=rows;self.features.dynamic_rows=0
        self.features.description.update(rows=rows,value_bytes=rows*self.width*2,
            feature_capacity_generation=self.generation)
        description=self.features.description
        description['content_bytes']=rows*self.width*2+description.get('label_bytes',0)+description.get('adjacency_cache_bytes',0)
        if runtime is not None:
            assert torch.equal(runtime.flag,self.features.cpu_mapping>=0)
        assert self.features.cached.untyped_storage().nbytes()==rows*self.width*2
        return dict(changed=True,seconds=time.monotonic()-start,generation=self.generation,
            old_feature_bytes=old_rows*self.width*2,feature_bytes=rows*self.width*2,
            copied_feature_bytes=rows*self.width*2,
            membership_rows_changed=hi-lo,
            ballast_bytes=0 if self.ballast is None else self.ballast.numel(),
            allocated_before=allocated_before,allocated_after=torch.cuda.memory_allocated(),
            exact_storage_bytes=self.features.cached.untyped_storage().nbytes())

    def close(self):
        torch.cuda.synchronize();self.ballast=None;self.mirror=None
