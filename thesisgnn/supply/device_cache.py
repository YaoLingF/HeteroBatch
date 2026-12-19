"""GPU-owned observed-future counts, exact cache values, no CPU N-map planner."""
import os
from pathlib import Path
import torch



class DeviceCache:
    def __init__(self,features,original,mode):
        from thesisgnn.kernels.build import extension
        self.ops = extension('device_cache')
        self.features=features;self.original=original;self.mode=mode;self.current=None
        n=features.dynamic_rows
        self.tags=torch.full((n,),-1,dtype=torch.int64,device='cuda')
        self.ages=torch.zeros(n,dtype=torch.int32,device='cuda')
        self.locks=torch.zeros(n//4,dtype=torch.int32,device='cuda')
        self.statistics=[];self.upload_refs=[]
    def __getattr__(self,name):return getattr(self.original,name)
    def fetch(self,ids,mapping,raw,cached,plan,n_cpu,x):
        task=self.current
        stats=torch.zeros(3,dtype=torch.int32,device='cuda')
        task.device_cache_stats=stats;self.statistics.append((task.record,stats))
        self.ops.fetch(ids,mapping,raw,cached,plan,n_cpu,x,self.tags,self.ages,self.features.static_rows,
                       task.index,task.mode=='cpu',stats)
    def clear(self):
        self.tags.fill_(-1);self.locks.zero_();self.ages.zero_()
        # A fully consumed epoch should have no outstanding CPU requests.
        outstanding=int((self.features.mapping< -1).sum())
        if outstanding:raise RuntimeError('Unconsumed device future counts: %d'%outstanding)
        self.statistics=[];self.upload_refs=[]
    def collect(self):
        if self.statistics:
            rows=torch.stack([v for _,v in self.statistics]).cpu().tolist()
            for (record,_),(hit,miss,admit) in zip(self.statistics,rows):
                record.update(cache_hits=hit,cache_uva_misses=miss,cache_admitted=admit)
        self.statistics=[]
