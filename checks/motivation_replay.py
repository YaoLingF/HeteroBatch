"""Independent Python/compiled replay equivalence and lifetime accounting."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from thesisgnn.paths import BUILD
from thesisgnn.utils.common import before_import,sha,save


def reference(batches,capacity,horizon,flush):
    cache=OrderedDict();hits=admissions=evictions=unused=without_future=0
    bh=[];ba=[];bu=[]
    for i,batch in enumerate(batches):
        h=a=u=0;misses=[]
        for node in batch:
            if node in cache:
                h+=1;cache[node]=True;cache.move_to_end(node)
            else:misses.append(node)
        future=set(n for b in batches[i+1:i+1+horizon] for n in b)
        for node in misses:
            if horizon and node not in future:continue
            if len(cache)==capacity:
                old,used=cache.popitem(last=False);evictions+=1
                if not used:unused+=1;u+=1
            cache[node]=False;admissions+=1;a+=1
            if not any(node in b for b in batches[i+1:]):without_future+=1
        hits+=h;bh.append(h);ba.append(a);bu.append(u)
    live_unused=sum(not v for v in cache.values())
    result=dict(requests=sum(map(len,batches)),hits=hits,admissions=admissions,evictions=evictions,
        unused_evictions=unused,live_at_end=len(cache),unused_live_at_end=live_unused,
        admissions_with_no_next_demand_in_trace=without_future,closed_lifetimes=admissions if flush else evictions,
        zero_hit_closed_lifetimes=unused+(live_unused if flush else 0),batch_hits=bh,batch_admissions=ba,batch_unused_evictions=bu)
    horizons=[]
    for horizon in (1,8,16,32):
        eligible=absent=0
        for i,b in enumerate(batches):
            if i+horizon>=len(batches):continue
            future=set(n for row in batches[i+1:i+1+horizon] for n in row)
            eligible+=len(b);absent+=sum(n not in future for n in b)
        horizons.append(dict(horizon_batches=horizon,eligible_cold_requests=eligible,no_next_within_horizon=absent))
    result['reuse_horizons']=horizons;return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    before_import()
    import numpy as np
    import torch
    from torch.utils.cpp_extension import load
    torch.set_num_threads(1)
    cpp=ROOT/'experiments/motivation_replay.cpp';digest=sha(cpp)
    folder=BUILD/('motivation-replay-'+digest[:16]);folder.mkdir(parents=True,exist_ok=True)
    replay=load(name='motivation_replay_'+digest[:16],sources=[str(cpp)],build_directory=str(folder),extra_cflags=['-O3'],verbose=False)
    rng=random.Random(43209);cases=0
    for size in (0,1,4,40):
        batches=[rng.sample(range(17),rng.randrange(0,8)) for _ in range(size)]
        ids=np.asarray([n for b in batches for n in b],dtype=np.int32)
        offsets=np.asarray([0]+[sum(map(len,batches[:i+1])) for i in range(len(batches))],dtype=np.int64)
        for capacity in (1,3,20):
            for horizon in (0,1,16):
                for flush in (False,True):
                    actual=replay.analyze(ids,offsets,17,capacity,horizon,flush)
                    expected=reference(batches,capacity,horizon,flush)
                    assert actual==expected,(size,capacity,horizon,flush,actual,expected)
                    assert actual['admissions']==actual['evictions']+actual['live_at_end']
                    assert 0<=actual['zero_hit_closed_lifetimes']<=actual['closed_lifetimes']
                    cases+=1
    assert not torch.cuda.is_initialized()
    result=dict(status='passed',independent_equivalence_cases=cases,
        covers=['empty trace','capacity overflow','batch read-before-admit','future-H filtering','epoch flush vs right censoring','reuse horizon edge exclusion'],
        CUDA_context_created=False,cpp_sha256=digest)
    save(a.out,result);print(json.dumps(result))


if __name__=='__main__':main()
