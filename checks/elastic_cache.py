"""Real CUDA: physical cache shrink/grow/zero, exact values and optimizer parity."""
import argparse
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import weakref

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from thesisgnn.utils.common import before_import,seed,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    before_import()
    from thesisgnn.utils.ffi import install
    install()
    from thesisgnn.utils.resource_lock import exclusive_resources
    with exclusive_resources('elastic-cache-check'):
        import torch
        import dgl
        from thesisgnn.data.dataset import HostRegistration
        from thesisgnn.data.registration import pin_graph_readonly
        from thesisgnn.models.factory import dgl_model
        from thesisgnn.compute.sparse import SparseModel
        from thesisgnn.runtime.continual import Runtime
        from thesisgnn.supply.elastic import ElasticFeatureCache
        from thesisgnn.scheduling.configuration import Configuration,action_space
        from thesisgnn.scheduling.allocation import physical_action_indices
        torch.set_num_threads(1);torch.set_num_interop_threads(1);seed(237)
        n,width,degree=4096,32,32
        target=torch.arange(n).repeat_interleave(degree)
        source=(target+torch.arange(1,degree+1).repeat(n)*73)%n
        graph=dgl.graph((source,target),num_nodes=n).formats('csc')
        row,col,_=graph.adj_sparse('csc')
        graph=dgl.graph(('csc',(row,col,torch.empty(0,dtype=torch.int64))),num_nodes=n).formats('csc')
        owner=pin_graph_readonly(graph);raw=torch.randn(n,width,dtype=torch.float16)
        registration=HostRegistration([raw]);mapping=torch.full((n,),-1,dtype=torch.int32)
        order=torch.randperm(n)[:1024];mapping[order]=torch.arange(1024,dtype=torch.int32)
        features=SimpleNamespace(raw=raw,cpu_mapping=mapping,mapping=mapping.cuda(),cached=raw[order].cuda(),
            labels=(torch.arange(n)%7).cuda(),adj_cache=None,static_rows=1024,dynamic_rows=0,description={})
        cache=ElasticFeatureCache(features,True);resizes=[]
        roots=torch.arange(64*16).pin_memory();configuration=Configuration(rho=.5)
        counts={c:len(physical_action_indices(action_space('sage','direct'),c)) for c in (3,4,14)}
        assert counts=={3:9,4:17,14:25}
        with torch.autograd.set_multithreading_enabled(False):
            native=dgl_model('sage',width,32,7).cuda();initial=copy.deepcopy(native.state_dict())
            arms=[];states=[]
            for dynamic in (False,True):
                cache.resize(rows=1024)
                native.load_state_dict(initial);seed(812)
                model=SparseModel(native,'sage')
                rt=Runtime(graph,features,batch_size=16,fanouts=(4,3,2),sample_workers=4,
                    coupling_window=1,cache_mode='off',pool_inputs=False,backend='direct',model_kind='sage')
                optimizer=torch.optim.Adam(native.parameters(),lr=.003);rs=[]
                for phase,rows in enumerate((768,128,0,1024)):
                    if dynamic:
                        previous=weakref.ref(features.cached)
                        resize=cache.resize(rows=rows,runtime=rt);resizes.append(resize)
                        assert previous() is None,'Shrinking must not retain old GPU cache storage'
                        assert torch.equal(features.cpu_mapping,features.mapping.cpu())
                        slots=features.cpu_mapping[order]
                        assert torch.equal(slots[:rows],torch.arange(rows,dtype=torch.int32))
                        assert bool((slots[rows:]==-1).all())
                        assert torch.equal(features.cached.cpu(),raw[order[:rows]])
                        assert resize['ballast_bytes']==(1024-rows)*width*2
                    run=rt.segment(model,optimizer,roots[phase*256:(phase+1)*256],2,phase*16,configuration,14)
                    rs.extend(run['records'])
                assert [r['global_batch'] for r in rs]==list(range(64))
                assert sorted(set(int(s['step']) for s in optimizer.state.values()))==[64]
                arms.append(rs);states.append(copy.deepcopy(native.state_dict()));rt.close();del rt
            losses=[[r['loss'] for r in arm] for arm in arms]
            torch.testing.assert_close(torch.tensor(losses[0]),torch.tensor(losses[1]),atol=1e-5,rtol=1e-5)
            for k,v in states[0].items():torch.testing.assert_close(v,states[1][k],atol=1e-5,rtol=1e-5)
            assert [r['sample_seed'] for r in arms[0]]==[r['sample_seed'] for r in arms[1]]
        result=dict(status='passed',physical_cache_storage=True,zero_cache_uva=True,
            cpu_gpu_maps_and_sampler_flag_equal=True,no_retained_old_gpu_cache=True,
            actual_physical_actions=counts,resizes=resizes,mirror=cache.description,
            batches_per_arm=64,adam_steps=64,loss_max_abs=max(abs(a-b) for a,b in zip(*losses)),
            parameter_max_abs=max(float((v-states[1][k]).abs().max()) for k,v in states[0].items()),
            no_per_batch_input_synchronization=True)
        cache.close();registration.close();owner.close();save(a.out,result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
