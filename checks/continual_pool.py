"""Exercise input donation through segment(), including real asynchronous reuse."""
import argparse
import copy
import json
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from thesisgnn.utils.common import before_import,seed,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reclaim-private',action='store_true');a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    before_import()
    from thesisgnn.utils.ffi import install
    install()
    from thesisgnn.utils.resource_lock import exclusive_resources
    with exclusive_resources('continual-pool-check'):
        import torch
        import dgl
        from thesisgnn.data.dataset import HostRegistration
        from thesisgnn.data.registration import pin_graph_readonly
        from thesisgnn.models.factory import dgl_model
        from thesisgnn.compute.owned_gcn import install as owned
        from thesisgnn.compute.attention import create_model
        from thesisgnn.runtime.continual import Runtime
        from thesisgnn.scheduling.configuration import Configuration
        torch.set_num_threads(1);torch.set_num_interop_threads(1);seed(237)
        n,width,degree=4096,32,32
        target=torch.arange(n).repeat_interleave(degree)
        source=(target+torch.arange(1,degree+1).repeat(n)*73)%n
        graph=dgl.graph((source,target),num_nodes=n).formats('csc')
        row,col,_=graph.adj_sparse('csc')
        graph=dgl.graph(('csc',(row,col,torch.empty(0,dtype=torch.int64))),num_nodes=n).formats('csc')
        owner=pin_graph_readonly(graph)
        raw=torch.randn(n,width,dtype=torch.float16);registration=HostRegistration([raw])
        mapping=torch.full((n,),-1,dtype=torch.int32);mapping[:1024]=torch.arange(1024,dtype=torch.int32)
        features=SimpleNamespace(raw=raw,cpu_mapping=mapping,mapping=mapping.cuda(),cached=raw[:1024].cuda(),
            labels=(torch.arange(n)%7).cuda(),adj_cache=None,static_rows=1024,dynamic_rows=0)
        roots=torch.arange(64*16).pin_memory();configuration=Configuration();cases=[]
        with torch.autograd.set_multithreading_enabled(False):
            for kind,hidden,backend in [('sage',32,'native'),('gcn',16,'guarded'),('gat',64,'fast')]:
                native=dgl_model(kind,width,hidden,7).cuda();initial=copy.deepcopy(native.state_dict())
                model=owned(native) if backend=='guarded' else create_model(native) if backend=='fast' else native
                arms=[];states=[]
                for pooled in (False,True):
                    native.load_state_dict(initial);seed(812)
                    rt=Runtime(graph,features,batch_size=16,fanouts=(4,3,2),sample_workers=4,
                        coupling_window=1,cache_mode='off',pool_inputs=pooled,
                        reclaim_private_inputs=pooled and a.reclaim_private,backend=backend,model_kind=kind)
                    if pooled and a.reclaim_private:
                        # A tiny fast workload can use the pool for every batch,
                        # never creating a private fallback. Seed idle retired
                        # slot allocations explicitly so reclamation is tested
                        # without relying on host/GPU scheduling luck.
                        for slot in rt.slots:slot.input(1)
                    opt=torch.optim.Adam(native.parameters(),lr=.003)
                    run=rt.segment(model,opt,roots,3,0,configuration,14)
                    used=sum(bool(r.get('input_pool')) for r in run['records'])
                    if pooled:
                        assert used>1,('Pool release was not reached by segment()',used)
                        assert rt.input_pool.released is not None
                        if a.reclaim_private:
                            assert any(r.get('private_input_released_bytes',0)>0 for r in run['records']), 'Reclaim path never exercised'
                    assert sorted(set(int(s['step']) for s in opt.state.values()))==[64]
                    states.append(copy.deepcopy(native.state_dict()));arms.append(run)
                    rt.close()
                losses=[[r['loss'] for r in arm['records']] for arm in arms]
                torch.testing.assert_close(torch.tensor(losses[0]),torch.tensor(losses[1]),atol=1e-5,rtol=1e-5)
                for k,v in states[0].items():torch.testing.assert_close(v,states[1][k],atol=1e-5,rtol=1e-5)
                assert [r['sample_seed'] for r in arms[0]['records']]==[r['sample_seed'] for r in arms[1]['records']]
                cases.append(dict(model=kind,backend=backend,batches=64,pooled_batches=used,
                    loss_max_abs=max(abs(l-r) for l,r in zip(*losses)),
                    parameter_max_abs=max(float((v-states[1][k]).abs().max()) for k,v in states[0].items()),
                    adam_steps=64,no_per_batch_input_synchronization=True,
                    reclaimed_fallbacks=a.reclaim_private,
                    seeded_idle_private_buffers=a.reclaim_private,
                    reclaim_events=sum(r.get('private_input_released_bytes',0)>0 for r in arms[1]['records'])))
        registration.close();owner.close()
        result=dict(status='passed',cases=cases,regression='segment must publish backward completion before donated-input reuse')
        save(a.out,result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        if '--out' in sys.argv:
            target=Path(sys.argv[sys.argv.index('--out')+1])
            if not target.exists():save(target,dict(status='failed',error=traceback.format_exc()))
        raise
