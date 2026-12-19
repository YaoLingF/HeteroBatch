"""Bounded CUDA qualification of all four routes and joint cache generations.

Input/value checks deliberately synchronize and are not performance results.
This runs only when the user starts the suite, before the real-graph jobs.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from thesisgnn.utils.common import before_import, seed, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    before_import()
    from thesisgnn.utils.ffi import install
    install()
    from thesisgnn.utils.resource_lock import exclusive_resources
    with exclusive_resources('joint-pipeline-qualification'):
        import torch
        import dgl
        from thesisgnn.data.dataset import HostRegistration
        from thesisgnn.data.registration import pin_graph_readonly
        from thesisgnn.models.factory import dgl_model
        from thesisgnn.compute.sparse import SparseModel
        from thesisgnn.compute.owned_gcn import install as owned
        from thesisgnn.compute.attention_normalizer import create_model
        from thesisgnn.compute.direct import Preaggregated
        from thesisgnn.runtime.joint import Runtime
        from thesisgnn.supply.joint import JointFeatureCache
        from thesisgnn.scheduling.configuration import shared_action_space
        from thesisgnn.scheduling.adaptive_controls import Controller
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        seed(173)
        n, width, degree = 2048, 32, 8
        destinations = torch.arange(n).repeat_interleave(degree)
        sources = (destinations + torch.arange(1,degree+1).repeat(n)*37) % n
        graph = dgl.graph((sources,destinations),num_nodes=n).formats('csc')
        row,col,_ = graph.adj_sparse('csc')
        graph = dgl.graph(('csc',(row,col,torch.empty(0,dtype=torch.int64))),num_nodes=n).formats('csc')
        graph_owner = pin_graph_readonly(graph)
        raw = torch.randn(n,width,dtype=torch.float16)
        pin = HostRegistration([raw])
        actions = shared_action_space()
        fixed = []
        for alpha,rho in ((0.,0.),(0.,1.),(1.,0.),(1.,1.)):
            index = next(i for i,c in enumerate(actions) if c.alpha==alpha and c.rho==rho
                and (c.sample_cores,c.gather_cores)==(12,2))
            fixed.append('fixed:'+str(index))
        checks = []
        with torch.autograd.set_multithreading_enabled(False):
            for kind in ('sage','gcn','gat'):
                for control in (*fixed,'ppo-resource'):
                    mapping = torch.full((n,),-1,dtype=torch.int32)
                    labels = (torch.arange(n)%7).cuda()
                    features = SimpleNamespace(raw=raw,cpu_mapping=mapping,mapping=mapping.cuda(),
                        cached=torch.empty((0,width),dtype=torch.float16,device='cuda'),labels=labels,
                        adj_cache=None,static_rows=0,dynamic_rows=0,description={})
                    cache = JointFeatureCache(features,prepared_mirror=(torch.arange(n),raw.clone().pin_memory()),
                        dynamic_mib=1/64)
                    native = dgl_model(kind,width,16 if kind=='gcn' else 32,7).cuda().train()
                    model = SparseModel(native,'sage') if kind=='sage' else owned(native) if kind=='gcn' else create_model(native)
                    rt = Runtime(graph,features,batch_size=8,fanouts=(4,3,2),sample_workers=12,
                        gpu_slots=3,train_ahead=2,cold_allocation='locality',
                        backend={'sage':'direct','gcn':'guarded','gat':'native'}[kind],model_kind=kind,
                        pool_inputs=kind=='gcn',reclaim_private_inputs=kind=='gcn')
                    opt = torch.optim.Adam(native.parameters(),lr=.003)
                    policy = Controller(control,actions,seed=59,rollout_windows=2,steps=2)
                    roots = torch.arange(512).pin_memory()
                    phases = ((1024,14),(0,4),(1536,14)) if control=='ppo-resource' else ((1024,14),)
                    rows = []
                    observed = [0]
                    def validate(pack):
                        x = raw[pack.ids.cpu()].cuda().float()
                        if isinstance(pack.x,Preaggregated):
                            adjacency = pack.blocks[0]
                            rp,ci,_ = adjacency.adj_sparse('csc')
                            count = adjacency.num_dst_nodes()
                            targets = torch.repeat_interleave(torch.arange(count,device='cuda'),
                                rp[1:]-rp[:-1],output_size=ci.numel())
                            aggregate = torch.zeros((count,width),device='cuda')
                            aggregate.index_add_(0,targets,x[ci])
                            aggregate /= (rp[1:]-rp[:-1]).clamp(min=1).float().view(-1,1)
                            torch.testing.assert_close(pack.x.aggregate,aggregate,atol=1e-5,rtol=1e-5)
                            torch.testing.assert_close(pack.x.self_features,x[:count],atol=0,rtol=0)
                        else:
                            torch.testing.assert_close(pack.x,x,atol=0,rtol=0)
                        observed[0] += 1
                    for epoch,(capacity,cores) in enumerate(phases):
                        move = cache.resize(rows=capacity,runtime=rt)
                        assert torch.equal(rt.flag,features.cpu_mapping>=0)
                        run = rt.controlled_epoch(model,opt,roots,epoch,actions,policy,cores,
                            cache.generation,capacity/cache.maximum_rows,window=32,
                            lookahead=16,score_discard=16,validate=validate,terminal=epoch==len(phases)-1)
                        assert run['batches']==64
                        assert sorted({int(s['step']) for s in opt.state.values()})==[(epoch+1)*64]
                        assert not bool((features.mapping < -1).any())
                        rows.append(dict(capacity=capacity,cores=cores,move=move,
                            dynamic_rows=run['dynamic_rows'],input_pool_batches=run['input_pool_batches'],
                            normalizer_invocations=run.get('normalizer_invocations'),
                            cache_statistics=run['cache_statistics']))
                    policy.finish()
                    if control=='ppo-resource':
                        assert policy.policy.version>0 and policy.policy.total_transitions==6
                    assert observed[0]==64*len(phases)
                    checks.append(dict(model=kind,controller=control,batches=observed[0],phases=rows,
                        policy_updates=policy.policy.version if policy.policy else 0))
                    policy.close()
                    rt.close()
                    cache.close()
        pin.close()
        graph_owner.close()
        output = dict(status='passed',cases=checks,total_batches=sum(c['batches'] for c in checks),
            scope='Toy CUDA input correctness, route coverage, zero/shrink/grow, finite training, actual PPO updates; not speed or full convergence')
        save(args.out,output)
        print(json.dumps(dict(status=output['status'],cases=len(checks),batches=output['total_batches'])),flush=True)


if __name__=='__main__':
    main()
