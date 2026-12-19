"""Exercise actual sampler hop ordering on a regular 32-neighbor CUDA graph."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from thesisgnn.utils.common import before_import,save,seed
from thesisgnn.paths import WORKSPACE
from experiments.supplement_protocol import FANOUTS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('custom','official'),required=True)
    p.add_argument('--workspace',type=Path,default=WORKSPACE)
    p.add_argument('--salient-extension-dir',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    before_import()
    if args.mode=='custom':
        from thesisgnn.utils.ffi import install
        install()
    from thesisgnn.utils.resource_lock import exclusive_resources
    with exclusive_resources('supplement-fanout-'+args.mode):
        import torch
        import dgl
        torch.set_num_threads(1);torch.set_num_interop_threads(1);seed(307)
        n,degree=2048,32
        destination=torch.arange(n).repeat_interleave(degree)
        source=(destination+torch.arange(1,degree+1).repeat(n)*37)%n
        graph=dgl.graph((source,destination),num_nodes=n).formats('csc')
        adjacency=graph.adj_tensors if hasattr(graph,'adj_tensors') else graph.adj_sparse
        row,col,_=adjacency('csc')
        # Keep only immutable CSC, as in the real prepared-graph loader. Pinning
        # both generated COO and CSC can overlap host allocations on tiny graphs.
        graph=dgl.graph(('csc',(row,col,torch.empty(0,dtype=torch.int64))),num_nodes=n).formats('csc')
        owner=None
        if args.mode=='custom':
            from thesisgnn.data.registration import pin_graph_readonly
            owner=pin_graph_readonly(graph)
            from thesisgnn.sampling.gpu import GPUSampler
            from thesisgnn.sampling.native import extension
            from thesisgnn.sampling.keyed import extension as keyed_extension
            native=extension();keyed=keyed_extension()
            sys.path.insert(0,str(args.workspace/'baselines/MorphGL'))
            from third_party.ducati.NeighborSamplerWithCache import NeighborSamplerWithCache
            from third_party.salient.fast_trainer.samplers import FastSampler,FastSamplerConfig
        else:
            graph.pin_memory_()
            if args.salient_extension_dir is None:raise ValueError('Supply the author extension path')
            sys.path[:0]=[str(args.salient_extension_dir),str(args.workspace/'external/SALIENT_artifact_d89c185')]
            from fast_trainer.samplers import FastSampler,FastSamplerConfig
        roots=torch.arange(8).long().pin_memory()
        x=torch.randn(n,16,dtype=torch.float16);y=torch.arange(n)%7
        checks=[]
        def record(route,fanouts,pointers):
            actual=[torch.unique(ptr[1:]-ptr[:-1]).cpu().tolist() for ptr in pointers]
            expected=[[k] for k in reversed(fanouts)]
            assert actual==expected,(route,fanouts,actual,expected)
            checks.append(dict(route=route,root_to_outer_fanouts=list(fanouts),
                forward_layer_neighbor_counts=actual))
        def blocks_record(route,fanouts,blocks):
            actual=[torch.unique(block.in_degrees()).cpu().tolist() for block in blocks]
            assert actual==[[k] for k in reversed(fanouts)],(route,actual,fanouts)
            checks.append(dict(route=route,root_to_outer_fanouts=list(fanouts),
                forward_layer_neighbor_counts=actual))
        for fanouts in FANOUTS:
            if args.mode=='custom':
                flag=torch.zeros(n,dtype=torch.bool)
                _,adjs,_,_=native.sample_supply(roots,list(fanouts),row,col,True,True,5489,flag,16,32)
                record('ours-native-cpu',fanouts,[a[0] for a in adjs])
                _,adjs,_,_=keyed.sample_keyed(roots,list(fanouts),row,col,5489,flag)
                record('ours-W16-keyed-cpu',fanouts,[a[0] for a in adjs])
                _,_,blocks=GPUSampler(graph,fanouts).sample(roots)
                blocks_record('ours-GPU-UVA',fanouts,blocks)
                sampler=NeighborSamplerWithCache(row.cuda(),col.cuda(),list(reversed(fanouts)))
                _,_,blocks=sampler.sample(graph,roots.cuda())
                blocks_record('MorphGL-and-DUCATI-author-GPU',fanouts,blocks)
            else:
                _,_,blocks=dgl.dataloading.NeighborSampler(list(reversed(fanouts)),replace=False).sample_blocks(graph,roots.cuda())
                blocks_record('official-DGL-UVA',fanouts,blocks)
            config=FastSamplerConfig(x=x,y=y.unsqueeze(-1),rowptr=row,col=col,idx=roots,
                batch_size=8,sizes=list(fanouts),skip_nonfull_batch=False,pin_memory=True)
            loader=FastSampler(2,1,config)
            iterator=iter(loader);batch=next(iterator)
            pointers=[a[0] for a in batch.adjs] if args.mode=='custom' else [a.adj_t.csr()[0] for a in batch.adjs]
            record('MorphGL-author-CPU' if args.mode=='custom' else 'standalone-SALIENT-CPU',fanouts,pointers)
            del batch,iterator,loader
        torch.cuda.synchronize()
        if owner is not None:owner.close()
        else:graph.unpin_memory_()
        result=dict(status='passed',mode=args.mode,gpu=torch.cuda.get_device_name(),
            original_degree=degree,checks=checks,
            scope='Actual sampler layer-degree assertions on a regular toy graph; not throughput measurements.')
        save(args.out,result);print(json.dumps(dict(status='passed',mode=args.mode,checks=len(checks))))


if __name__=='__main__':main()
