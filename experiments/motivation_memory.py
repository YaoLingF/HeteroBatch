"""Real sampled-block compute memory probes; same topology/weights per pair.

No feature value cache is installed: this isolates input and autograd workspace.
Torch allocated/reserved and driver snapshots are distinct measurements.
"""
import argparse
import copy
import csv
import gc
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from thesisgnn.utils.common import before_import,save,sha,seed,make_model,roots_for
from thesisgnn.utils.resource_lock import exclusive_resources


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',default=['uk','twitter','ogbn-papers100M'])
    p.add_argument('--samples',type=int,default=3)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'memory-summary.csv').exists():raise FileExistsError(a.out)
    before_import()
    from thesisgnn.utils.ffi import install
    install()
    with exclusive_resources('motivation-real-block-compute-memory'):
        import numpy as np
        import torch
        import torch.nn.functional as F
        import dgl
        from dgl.heterograph import DGLBlock
        from dgl.heterograph_index import create_unitgraph_from_csr
        from thesisgnn.data.dataset import Dataset,HostRegistration
        from thesisgnn.sampling.native import extension as sampler_extension
        from thesisgnn.supply.direct import extension as supply_extension
        from thesisgnn.kernels.build import extension
        from thesisgnn.compute.sparse import SparseModel
        from thesisgnn.compute.direct import Preaggregated
        from thesisgnn.compute.owned_gcn import install as owned,grant
        from thesisgnn.compute.attention_normalizer import create_model as normalizer
        torch.set_num_threads(1);torch.set_num_interop_threads(1);seed(0)
        sampler=sampler_extension();supply=supply_extension();direct=extension('direct_aggregate')
        extension('attention_normalizer')
        rows=[];saved_rows=[];stage_rows=[];pairs=[]

        def snapshot(stage,ledger):
            torch.cuda.synchronize();free,total=torch.cuda.mem_get_info()
            row=dict(stage=stage,allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
                     peak_allocated_bytes=torch.cuda.max_memory_allocated(),driver_used_bytes=total-free)
            ledger.append(row);return row

        for dataset in a.datasets:
            data=Dataset(dataset)
            data.owners.append(HostRegistration([data.x]))
            flag=torch.zeros(data.n,dtype=torch.bool)
            mapping=torch.full((data.n,),-1,dtype=torch.int32,device='cuda')
            empty=torch.empty(0,device='cuda');empty_ids=torch.empty(0,dtype=torch.long,device='cuda')
            empty_locations=torch.empty(0,dtype=torch.int32,device='cuda')
            cached=torch.empty((0,data.width),dtype=torch.float16,device='cuda')
            roots=roots_for(data,160001+7919)
            chunks=list(roots.split(1024))
            selected=[0,len(chunks)//2,len(chunks)-1][:a.samples]
            for sample,batch_index in enumerate(selected):
                ids,adjs,positions,cold=sampler.sample_supply(chunks[batch_index],[15,10,5],data.row,data.col,
                    True,True,(5489+104729+batch_index)%2**32,flag,16,32)
                ids_cpu=ids.flatten();gpu_ids=ids_cpu.cuda();blocks=[]
                for row,col,_,size in adjs:
                    index=create_unitgraph_from_csr(2,size[1],size[0],row.cuda(),col.cuda(),empty_ids,['coo','csr','csc'],True)
                    block=DGLBlock(index,(['_N'],['_N']),['_E'])
                    block.srcdata[dgl.NID]=gpu_ids[:size[1]];block.dstdata[dgl.NID]=gpu_ids[:size[0]]
                    block.create_formats_();blocks.append(block)
                labels=data.y[chunks[batch_index]].cuda()
                first_row,first_col,_=blocks[0].adj_sparse('csc')
                for kind in ('sage','gcn','gat'):
                    variant_names=['native',{'sage':'direct','gcn':'owned','gat':'normalizer'}[kind]]
                    if sample%2:variant_names.reverse()
                    results={}
                    for variant in variant_names:
                        for warmup in (True,False):
                            gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache();seed(0)
                            native,weight_path=make_model(kind,data.width,data.classes,dataset)
                            model=SparseModel(native,'sage') if variant=='direct' else owned(native) if variant=='owned' else normalizer(native) if variant=='normalizer' else native
                            model.train();optimizer=torch.optim.Adam(native.parameters(),lr=.003)
                            saved=[];stages=[];first_before={}
                            def packed(tensor):
                                if tensor.is_cuda:
                                    storage=tensor.untyped_storage()
                                    saved.append(dict(pointer=int(storage.data_ptr()),storage_bytes=storage.nbytes(),
                                        tensor_bytes=tensor.numel()*tensor.element_size(),shape=list(tensor.shape),dtype=str(tensor.dtype)))
                                return tensor
                            def unpacked(tensor):return tensor
                            hooks=[]
                            if variant!='direct':
                                first_layer=(native.layers if hasattr(native,'layers') else native.convs)[0]
                                def first_pre(*args):
                                    snapshot('first_layer_before',stages)
                                def first_post(*args):
                                    snapshot('first_layer_after',stages)
                                hooks.append(first_layer.register_forward_pre_hook(first_pre))
                                hooks.append(first_layer.register_forward_hook(first_post))
                            optimizer.zero_grad(set_to_none=True)
                            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                            baseline=snapshot('before_input',stages)
                            if variant=='direct':
                                aggregate,self_features=direct.direct(gpu_ids,mapping,empty_locations,empty_ids,cached,cached,
                                    data.x,0,first_row,first_col,empty,empty,False)
                                x=Preaggregated(aggregate,self_features)
                                input_bytes=(aggregate.numel()+self_features.numel())*4
                                input_pointers={aggregate.untyped_storage().data_ptr(),self_features.untyped_storage().data_ptr()}
                            else:
                                x=torch.empty((gpu_ids.numel(),data.width),dtype=torch.float32,device='cuda')
                                supply.fetch(gpu_ids,mapping,data.x,cached,empty_ids,0,x)
                                input_bytes=x.numel()*4;input_pointers={x.untyped_storage().data_ptr()}
                                if variant=='owned':grant(x)
                            snapshot('input_ready',stages)
                            with torch.autograd.graph.saved_tensors_hooks(packed,unpacked):
                                output=model(blocks,x);loss=F.nll_loss(output,labels)
                                snapshot('forward_end',stages)
                                loss.backward();snapshot('backward_end',stages)
                                optimizer.step();last=snapshot('optimizer_end',stages)
                            if not math.isfinite(float(loss.detach())):raise RuntimeError('Nonfinite memory-probe loss')
                            if not warmup:
                                parameters={p.untyped_storage().data_ptr() for p in native.parameters()}
                                unique={r['pointer']:r for r in saved}
                                full_shape=[gpu_ids.numel(),data.width]
                                full_new={r['pointer']:r for r in saved if r['shape']==full_shape and r['pointer'] not in input_pointers|parameters}
                                base=dict(dataset=dataset,model=kind,sample=sample,batch_index=batch_index,variant=variant)
                                result=dict(**base,source_nodes=gpu_ids.numel(),destination_nodes=blocks[0].num_dst_nodes(),
                                    sampled_edges=sum(b.num_edges() for b in blocks),training_roots=int(labels.numel()),
                                    materialized_input_bytes=input_bytes,dense_input_reference_bytes=gpu_ids.numel()*data.width*4,
                                    baseline_allocated_bytes=baseline['allocated_bytes'],
                                    peak_allocated_bytes=last['peak_allocated_bytes'],
                                    incremental_peak_bytes=last['peak_allocated_bytes']-baseline['allocated_bytes'],
                                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                    saved_unique_storage_bytes=sum(r['storage_bytes'] for r in unique.values()),
                                    saved_nonparameter_noninput_storage_bytes=sum(r['storage_bytes'] for ptr,r in unique.items() if ptr not in input_pointers|parameters),
                                    full_input_shaped_saved_new_bytes=sum(r['storage_bytes'] for r in full_new.values()),
                                    saved_tensor_calls=len(saved),loss=float(loss.detach()),weight_sha256=sha(weight_path))
                                rows.append(result)
                                for r in saved:saved_rows.append({**base,**r,'shape':json.dumps(r['shape'])})
                                for r in stages:stage_rows.append(dict(**base,**r))
                                results[variant]=dict(output=output.detach().cpu().numpy(),
                                    gradients={n:p.grad.detach().cpu().numpy().copy() for n,p in native.named_parameters()})
                                print(json.dumps(result),flush=True)
                            for hook in hooks:hook.remove()
                            del output,loss,x,optimizer,model,native
                            if variant=='direct':del aggregate,self_features
                            gc.collect();torch.cuda.synchronize()
                    native_result=results['native'];other=results[next(n for n in variant_names if n!='native')]
                    out_error=float(np.abs(native_result['output']-other['output']).max())
                    grad_error=max(float(np.abs(native_result['gradients'][n]-other['gradients'][n]).max()) for n in native_result['gradients'])
                    pairs.append(dict(dataset=dataset,model=kind,sample=sample,batch_index=batch_index,
                        output_max_abs=out_error,gradient_max_abs=grad_error,tolerance=1e-5,
                        absolute_check_passed=out_error<=1e-5 and grad_error<=1e-5,
                        scope='single-step same-input diagnostic; not multi-epoch convergence'))
                    save(a.out/'memory-status.json',dict(status='running',completed_pairs=len(pairs),dataset=dataset,model=kind))
                    del results
                del blocks,gpu_ids,labels,first_row,first_col,ids,ids_cpu,adjs,positions,cold
                gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
            del mapping,cached,empty,empty_ids,empty_locations,flag,roots,chunks
            data.close();del data;gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
        for name,values in [('memory-summary.csv',rows),('memory-stages.csv',stage_rows),('memory-saved-tensors.csv',saved_rows),('memory-numerics.csv',pairs)]:
            with (a.out/name).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
        save(a.out/'memory-status.json',dict(status='complete',pairs=len(pairs),records=len(rows),source_sha256=sha(Path(__file__)),
            runtime_source='current ThesisGNN/code',
            scope='Three real sampled batches/graph/model, same topology and weights; all-UVA immutable raw input; no persistent feature cache, no training pipeline, no speedup claim.',
            saved_tensor_accounting='Unique storage byte sum is retention inventory, not a simultaneous peak or additive to allocated. Tensor hooks return original tensor without extra references.',
            numerical_failed_pairs=[p for p in pairs if not p['absolute_check_passed']]))


if __name__=='__main__':main()
