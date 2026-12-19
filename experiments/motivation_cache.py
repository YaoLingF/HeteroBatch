"""Sample real graphs, then quantify cold-demand reuse and wasted batch-LRU lifetimes.

This offline diagnostic is deliberately distinct from actual GPU C2 timing.
Known-lookahead reference admission does not model opportunistic GPU lock loss.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from thesisgnn.utils.common import before_import,save,sha
from thesisgnn.utils.resource_lock import exclusive_resources
from thesisgnn.paths import BUILD,data_root
from experiments.joint_protocol import cache_spec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',default=['uk','twitter','ogbn-papers100M'])
    p.add_argument('--cache-gib',type=float,default=15.)
    p.add_argument('--max-batches',type=int,default=0)
    p.add_argument('--keep-trace',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'cache-summary.csv').exists():raise FileExistsError(a.out)
    before_import()
    with exclusive_resources('motivation-cache-request-replay'):
        import numpy as np
        import torch
        from thesisgnn.sampling.keyed import extension
        from torch.utils.cpp_extension import load
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        native=extension()
        cpp=Path(__file__).with_name('motivation_replay.cpp')
        folder=BUILD/('motivation-replay-'+sha(cpp)[:16]);folder.mkdir(parents=True,exist_ok=True)
        replay=load(name='motivation_replay_'+sha(cpp)[:16],sources=[str(cpp)],
                    build_directory=str(folder),extra_cflags=['-O3'],verbose=False)
        # Known trace: a one-row cache evicts an unused node and flushes the tail.
        fixture=replay.analyze(np.array([1,2,2],np.int32),np.array([0,1,2,3],np.int64),4,1,0,True)
        assert fixture['admissions']==2 and fixture['hits']==1 and fixture['zero_hit_closed_lifetimes']==1
        out_rows=[];batch_rows=[];horizon_rows=[];cases=[]
        for dataset in a.datasets:
            path=data_root()/(dataset+'.cache');spec=cache_spec(path,a.cache_gib)
            rp=np.load(path/'rowptr.npy',mmap_mode='r');co=np.load(path/'col.npy',mmap_mode='r')
            counts=np.load(path/'nfeat_counts.npy',mmap_mode='r')
            row,col=torch.from_numpy(rp),torch.from_numpy(co)
            n=spec['nodes'];width=spec['width'];dyn=int(256*2**20)//(2*width)//4*4
            static=spec['feature_rows']-dyn
            ranking=np.argsort(-counts,kind='stable')
            flag=torch.zeros(n,dtype=torch.bool);flag[torch.from_numpy(ranking[:static].copy())]=True
            del ranking
            train=torch.from_numpy(np.load(path/'train_idx.npy').copy())
            generator=torch.Generator().manual_seed(160001+7919)
            roots=train[torch.randperm(train.numel(),generator=generator)]
            all_batches=list(roots.split(1024));batches=all_batches[:a.max_batches] if a.max_batches else all_batches
            complete=len(batches)==len(all_batches)
            for window in (1,16):
                tick=time.monotonic();cold=[];sizes=[];trace_sha=hashlib.sha256()
                def sample(item):
                    b,r=item
                    ids,adjs,positions,cold_ids=native.sample_keyed(r,[15,10,5],row,col,5489+104729+b//window,flag)
                    return ids.numel(),cold_ids.numpy().astype(np.int32,copy=True)
                with ThreadPoolExecutor(max_workers=12) as pool:
                    for b,(size,ids) in enumerate(pool.map(sample,enumerate(batches))):
                        cold.append(ids);sizes.append(size);trace_sha.update(ids.tobytes())
                        if b%64==0:save(a.out/'cache-status.json',dict(status='sampling',dataset=dataset,window=window,batch=b,total=len(batches)))
                offsets=np.concatenate((np.zeros(1,np.int64),np.cumsum([v.size for v in cold],dtype=np.int64)))
                ids=np.concatenate(cold);del cold
                trace_file=a.out/f'{dataset}-W{window}-cold-trace.npz'
                if a.keep_trace:np.savez_compressed(trace_file,ids=ids,offsets=offsets,input_rows=np.asarray(sizes,dtype=np.int64))
                payload=dict(dataset=dataset,window=window,batches=len(batches),complete_epoch=complete,
                    root_seed=167920,actual_root_seed=160001+7919,epoch=1,fanouts_from_roots=[15,10,5],
                    input_rows=sum(sizes),cold_requests=int(ids.size),static_rows=static,dynamic_rows=dyn,
                    feature_dim=width,cold_trace_sha256=trace_sha.hexdigest(),trace_file=str(trace_file) if a.keep_trace else None,
                    sampling_seconds=time.monotonic()-tick,policies=[])
                for mib in (64,256):
                    capacity=int(mib*2**20)//(width*2)
                    for policy,horizon in (('batch-lru-all',0),('batch-lru-future16-reference',16)):
                        result=replay.analyze(ids,offsets,n,capacity,horizon,complete)
                        bh=result.pop('batch_hits');ba=result.pop('batch_admissions');bu=result.pop('batch_unused_evictions')
                        horizons=result.pop('reuse_horizons')
                        base=dict(dataset=dataset,window=window,dynamic_mib=mib,policy=policy)
                        result.update(**base,zero_hit_closed_probability=result['zero_hit_closed_lifetimes']/max(1,result['closed_lifetimes']),
                            hit_rate=result['hits']/max(1,result['requests']),
                            logical_unused_write_mib=result['zero_hit_closed_lifetimes']*width*2/2**20,
                            right_censored_live=0 if complete else result['live_at_end'])
                        payload['policies'].append(result);out_rows.append(result)
                        for b,(h,ad,unused) in enumerate(zip(bh,ba,bu)):
                            batch_rows.append(dict(**base,batch=b,input_rows=sizes[b],cold_rows=int(offsets[b+1]-offsets[b]),hits=h,admissions=ad,unused_evictions=unused))
                        if mib==256 and horizon==0:
                            for h in horizons:horizon_rows.append(dict(dataset=dataset,window=window,**h,
                                probability=h['no_next_within_horizon']/max(1,h['eligible_cold_requests'])))
                save(a.out/f'{dataset}-W{window}-cache.json',payload);cases.append(payload)
                print(json.dumps(dict(dataset=dataset,window=window,batches=len(batches),cold_requests=int(ids.size),seconds=time.monotonic()-tick)),flush=True)
                del ids
            del row,col,rp,co,counts,flag,train,roots
        for name,rows in [('cache-summary.csv',out_rows),('cache-batches.csv',batch_rows),('cache-reuse-horizons.csv',horizon_rows)]:
            with (a.out/name).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        save(a.out/'cache-status.json',dict(status='complete',cases=len(cases),source_sha256=sha(Path(__file__)),replay_sha256=sha(cpp),
            diagnostic='Actual keyed CPU sampled requests; trace-only fully associative batch-LRU. Reference future16 sees trace IDs, not actual runtime-ready batches. No physical traffic or speed claim.',
            end_policy='Complete epochs flush cache at epoch end. Prefix traces retain explicit live right-censoring.'))


if __name__=='__main__':main()
