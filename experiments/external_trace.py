"""Native library paths under the useful-training dynamic resource contract.

SALIENT compatibility and pinned original FastSampler/PyG-prefetch paths are
separate methods. Sampling/library kernels are not replaced by ours.
"""
import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import subprocess
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from thesisgnn.utils.common import before_import,save,seed,make_model,roots_for,source_hashes,tensor_sha,sha,release_file_cache
from thesisgnn.utils.platform import cpu_ids
from thesisgnn.utils.resource_lock import exclusive_resources


def helper_affinity(cores,worker_pids=(),sampler_tids=()):
    helpers=set(cpu_ids()[:cores]);main=os.getpid();records=[]
    # Bookkeeping/CUDA threads can use the phase helpers and reserved CPU 14;
    # CPU sampling/gather workers remain inside the helper budget itself.
    for name in os.listdir('/proc/self/task'):
        tid=int(name)
        if tid==main:continue
        try:os.sched_setaffinity(tid,helpers if tid in sampler_tids else helpers|{cpu_ids()[14]})
        except ProcessLookupError:pass
    for pid in worker_pids:
        for name in os.listdir('/proc/%d/task'%pid):
            tid=int(name)
            try:os.sched_setaffinity(tid,helpers)
            except ProcessLookupError:continue
            records.append(dict(pid=pid,tid=tid,cpus=sorted(os.sched_getaffinity(tid))))
    for tid in sampler_tids:
        try:records.append(dict(pid=main,tid=tid,cpus=sorted(os.sched_getaffinity(tid))))
        except ProcessLookupError:pass
    os.sched_setaffinity(0,{cpu_ids()[15]})
    assert all(set(r['cpus'])<=helpers for r in records)
    return records


def worker_init(_):
    import torch
    torch.set_num_threads(1)  # inherit the phase's allowed helper CPUs on fork


class TorchSparseCollate:
    def __init__(self,data,fanouts=(15,10,5)):
        import torch
        from torch_sparse import SparseTensor
        from torch_geometric.loader import NeighborSampler
        adjacency=SparseTensor(rowptr=data.row,col=data.col,sparse_sizes=(data.n,data.n),is_sorted=True,trust_data=True)
        self.sampler=NeighborSampler(adjacency,sizes=list(fanouts),node_idx=torch.empty(0,dtype=torch.int64),return_e_id=False,num_workers=0)
        self.x=data.x;self.y=data.y

    def __call__(self,roots):
        size,ids,adjs=self.sampler.sample(roots)
        return size,ids,adjs,self.x[ids],self.y[ids[:size]]


def pyg_parity(kind,reference,candidate,fanouts=(15,10,5)):
    import torch
    import dgl
    from torch_sparse import SparseTensor
    from torch_geometric.loader.neighbor_sampler import Adj
    from thesisgnn.models.factory import parameter_pairs
    seed(7301);n=64
    graph=dgl.graph((torch.randint(n,(n*12,)),torch.arange(n).repeat_interleave(12)),num_nodes=n).formats('csc')
    ids,roots,blocks=dgl.dataloading.NeighborSampler(list(reversed(fanouts)),replace=False).sample_blocks(graph,torch.arange(8))
    adjs=[]
    for block in blocks:
        ptr,col,_=block.adj_tensors('csc');size=(block.num_src_nodes(),block.num_dst_nodes())
        adj=SparseTensor(rowptr=ptr,col=col,sparse_sizes=(size[1],size[0]),is_sorted=True,trust_data=True)
        adjs.append(Adj(adj,None,size).to('cuda'))
    width=reference.convs[0].fc.weight.shape[1] if kind=='gat' else reference.layers[0].weight.shape[0] if kind=='gcn' else reference.layers[0].fc_self.weight.shape[1]
    x=torch.randn(ids.numel(),width,device='cuda').half();reference.eval();candidate.eval()
    left=reference([b.to('cuda') for b in blocks],x);right=candidate(adjs,x)
    torch.testing.assert_close(left,right,atol=1e-5,rtol=1e-5)
    y=torch.arange(roots.numel(),device='cuda')%left.shape[1]
    torch.nn.functional.cross_entropy(left,y).backward();torch.nn.functional.cross_entropy(right,y).backward()
    differences={}
    for name,(a,b) in parameter_pairs(reference,candidate):
        torch.testing.assert_close(a.grad,b.grad,atol=1e-5,rtol=1e-5)
        differences[name]=float((a.grad-b.grad).abs().max())
    reference.zero_grad(set_to_none=True);candidate.zero_grad(set_to_none=True)
    reference.train();candidate.train()
    return dict(status='passed',output_max_abs=float((left-right).abs().max()),gradient_max_abs=differences,dropout_disabled=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=('dgl-uva','pyg','salient-compat','salient-native'),required=True)
    p.add_argument('--dataset',choices=('uk','twitter','ogbn-papers100M'),required=True)
    p.add_argument('--model',choices=('sage','gcn','gat'),default='sage')
    p.add_argument('--fanouts',nargs=3,type=int,default=[15,10,5],help='Three fanouts in root-to-outer-hop order')
    p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workspace-root',type=Path,required=True,help='External baseline implementations; never mutated')
    p.add_argument('--root-seed',type=int,default=30711);p.add_argument('--max-batches',type=int,default=0)
    p.add_argument('--pyg-sampler',choices=('torch-sparse','pyg-lib'),default='torch-sparse')
    p.add_argument('--pyg-workers',choices=('fixed14','phase'),default='fixed14',
        help='phase rebuilds the public loader at CPU-budget changes; all lifecycle costs remain in net')
    p.add_argument('--feature-ceiling-gib',type=float,default=12.)
    p.add_argument('--fixed-cache-gib',type=float,default=None,help='DGL conservative fixed-size control; no future trace fitting')
    p.add_argument('--salient-root',type=Path,help='Pinned original SALIENT artifact checkout, never mutated')
    p.add_argument('--salient-extension-dir',type=Path,help='Isolated original build containing fast_sampler.so')
    p.add_argument('--salient-queue',type=int,default=48)
    a=p.parse_args()
    if any(k<1 for k in a.fanouts):p.error('Three positive root-to-outer fanouts are required')
    if a.out.exists():p.error('Output exists')
    if a.max_batches<0:p.error('Invalid batch limit')
    if a.method=='salient-native' and (a.salient_root is None or a.salient_extension_dir is None or a.salient_queue<1):
        p.error('Native SALIENT requires explicit original source and extension paths')
    trace_bytes=a.trace.read_bytes();trace=json.loads(trace_bytes);phases=trace['phases']
    if not phases or any(not isinstance(s['cores'],int) or not 2<=s['cores']<=14 or not math.isfinite(s['feature_gib']) or not 0<=s['feature_gib']<=a.feature_ceiling_gib for s in phases):p.error('Invalid resource trace')
    if a.fixed_cache_gib is not None and (a.method!='dgl-uva' or not 0<=a.fixed_cache_gib<=min(s['feature_gib'] for s in phases)):p.error('Invalid fixed DGL cache budget')
    workspace=a.workspace_root.resolve();before_import()
    result=dict(status='waiting',pid=os.getpid(),config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        trace=trace,trace_sha256=hashlib.sha256(trace_bytes).hexdigest(),epochs=[])
    result['fanout_contract']='Config is root-to-outer order. Official DGL receives reversed layer-order fanouts; CPU FastSampler/pyg-lib receive root-to-outer fanouts.'
    save(a.out,result);data=telemetry=thread=loader=iterator=trainer=None;stop=threading.Event();samples=[];errors=[]
    with exclusive_resources('external-trace-'+a.method+'-'+a.dataset+'-'+a.model):
        try:
            if a.method=='salient-compat':
                from thesisgnn.utils.ffi import install
                install()
            import torch
            import dgl
            from thesisgnn.data.dataset import Dataset,HostRegistration
            from thesisgnn.models.factory import pyg_model,copy_dgl_to_pyg,parameter_pairs
            from thesisgnn.utils.monitor import Monitor
            if a.method!='salient-compat' and hasattr(dgl.sampling,'sample_neighbors_with_cache'):
                raise RuntimeError('DGL/PyG use the official environment, never custom DGL')
            torch.set_num_threads(1);torch.set_num_interop_threads(1);seed(0)
            started=time.monotonic();hashes=source_hashes();external_files=[]
            release_file_cache(a.dataset);data=Dataset(a.dataset);data.prefault()
            native,weights=make_model(a.model,data.width,data.classes,a.dataset);model=native;adapter_init_seconds=0.
            result['initial_parameters_sha256']={k:tensor_sha(v) for k,v in native.state_dict().items()}
            sampler_tids=set();seen_ranges=[]
            if a.method in ('pyg','salient-native'):
                model=pyg_model(a.model,data.width,dict(sage=256,gcn=16,gat=64)[a.model],data.classes).cuda().train()
                copy_dgl_to_pyg(native,model);result['model_parity']=pyg_parity(a.model,native,model,a.fanouts)
            if a.method=='pyg':
                adapter_started=time.monotonic();shared_roots=roots_for(data,a.root_seed,a.max_batches).clone().share_memory_()
                if a.pyg_sampler=='pyg-lib':
                    isolated=workspace/'external/pyg-lib-0.4.0-pt20cu118/extracted';sys.path.insert(0,str(isolated))
                    path=workspace/'baselines/pyglib_block_adapter.py';external_files.append(path)
                    spec=importlib.util.spec_from_file_location('_trace_public_pyg_blocks',path)
                    adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
                    collate=adapter.PyGLibCollate(data,a.fanouts);sampler_name='pyg_lib.sampler.neighbor_sample via per-hop adapter'
                else:
                    collate=TorchSparseCollate(data,a.fanouts);sampler_name='public PyG NeighborSampler.sample with torch_sparse backend'
                def make_pyg_loader(workers):
                    return torch.utils.data.DataLoader(shared_roots,batch_size=1024,shuffle=False,num_workers=workers,
                        collate_fn=collate,pin_memory=True,persistent_workers=True,prefetch_factor=2,worker_init_fn=worker_init)
                loader=make_pyg_loader(phases[0]['cores'] if a.pyg_workers=='phase' else 14)
                adapter_init_seconds+=time.monotonic()-adapter_started
                import torch_geometric,torch_sparse
                result['pyg_software']=dict(torch_geometric=torch_geometric.__version__,torch_sparse=torch_sparse.__version__,public_sampler=sampler_name)
            elif a.method=='dgl-uva':
                data.register();data.owners.append(HostRegistration([data.y]))
                data.graph.ndata['x']=data.x;data.graph.ndata['y']=data.y
                sampler=dgl.dataloading.NeighborSampler(list(reversed(a.fanouts)),replace=False,prefetch_node_feats=['x'],prefetch_labels=['y'])
                result['cache_reset_adapter']='At capacity changes, retire loader/iterator and clear graph._gpu_caches; official DGL 1.1.3 has no public resize. Sampling and cache kernels unchanged. Constant capacity preserves the demand cache.'
            elif a.method=='salient-compat':
                sys.path.insert(0,str(workspace/'baselines/MorphGL'))
                from MorphGL.iterators import prepare_salient,Blank_iter
                from MorphGL.executor import MorphScheduledTrainer
                from third_party.salient.fast_trainer.samplers import FastSamplerIter,PreparedRawBatch
                folder=workspace/'baselines/MorphGL'
                external_files += [q for q in (folder/'MorphGL').glob('*.py')]
                external_files += [q for q in (folder/'third_party/salient').rglob('*') if q.is_file() and q.suffix in ('.py','.cpp','.h','.hpp')]
                adapter_started=time.monotonic()
                loader=prepare_salient(data.x,data.y.unsqueeze(-1),data.row,data.col,roots_for(data,a.root_seed,a.max_batches),1024,14,list(a.fanouts))
                loader.max_items_in_queue=min(48,len(loader))
                seen_ranges=[];sampler_tids=set()
                class AuditedIter(FastSamplerIter):
                    def __next__(self):
                        batch=self.session.blocking_get_batch()
                        if batch is None:raise StopIteration
                        self.pos+=1;seen_ranges.append(tuple(map(int,batch[-1])))
                        return PreparedRawBatch.from_fast_sampler(batch)
                class AuditedLoader:
                    def __iter__(self):
                        before=set(map(int,os.listdir('/proc/self/task')))
                        os.sched_setaffinity(0,set(cpu_ids()[:current_cores]))
                        try:item=AuditedIter(loader.num_threads,loader.max_items_in_queue,loader.cfg)
                        finally:os.sched_setaffinity(0,{cpu_ids()[15]})
                        sampler_tids.update(set(map(int,os.listdir('/proc/self/task')))-before)
                        helper_affinity(current_cores,sampler_tids=sampler_tids)
                        return item
                trainer=MorphScheduledTrainer(torch.device('cuda:0'),AuditedLoader(),Blank_iter(),model,None,None,0,0)
                adapter_init_seconds+=time.monotonic()-adapter_started
                result['baseline_scope']='MorphGL-bundled SALIENT FastSampler + author naive pipeline + matched DGL model; not standalone upstream SALIENT'
            else:
                original=a.salient_root.resolve();library_dir=a.salient_extension_dir.resolve()
                commit=subprocess.check_output(['git','-C',str(original),'rev-parse','HEAD'],text=True).strip()
                assert commit=='d89c185b2dd4f5389086b434d36c42aab096560e'
                sys.path[:0]=[str(library_dir),str(original)]
                import fast_sampler
                from fast_trainer.samplers import FastSampler,FastSamplerConfig
                from fast_trainer.transferers import DevicePrefetcher
                from fast_trainer.train import serial_train
                assert Path(fast_sampler.__file__).resolve()==library_dir/'fast_sampler.so'
                external_files.extend((original/'fast_trainer').glob('*.py'))
                external_files.extend((original/'fast_sampler').glob('*.cpp'))
                external_files.extend((original/'fast_sampler').glob('*.hpp'))
                external_files.extend((original/'fast_sampler').glob('*.h'))
                external_files.extend((original/'fast_sampler/parallel-hashmap/parallel_hashmap').glob('*.h'))
                external_files.extend([original/'fast_sampler/setup.py',library_dir/'fast_sampler.so'])
                adapter_started=time.monotonic()
                cfg=FastSamplerConfig(x=data.x,y=data.y.unsqueeze(-1),rowptr=data.row,col=data.col,
                    idx=roots_for(data,a.root_seed,a.max_batches),batch_size=1024,sizes=list(a.fanouts),skip_nonfull_batch=False,pin_memory=True)
                loader=FastSampler(14,min(a.salient_queue,cfg.get_num_batches()),cfg)
                native_helper_records=[]
                class AuditedNativeLoader:
                    def __iter__(self):
                        nonlocal native_helper_records
                        before=set(map(int,os.listdir('/proc/self/task')))
                        os.sched_setaffinity(0,set(cpu_ids()[:current_cores]))
                        try:item=iter(loader)
                        finally:os.sched_setaffinity(0,{cpu_ids()[15]})
                        sampler_tids.update(set(map(int,os.listdir('/proc/self/task')))-before)
                        native_helper_records=helper_affinity(current_cores,sampler_tids=sampler_tids)
                        return item
                native_loader=AuditedNativeLoader();adapter_init_seconds+=time.monotonic()-adapter_started
                result.update(baseline_scope='Original SALIENT artifact CPU extension, FastSampler, DevicePrefetcher and serial_train; common matched PyG model/training core; single GPU, queue recorded in config, no upstream multi-GPU claim',
                    salient_original_commit=commit,salient_extension_sha256=sha(library_dir/'fast_sampler.so'))
            external_hashes={str(q.relative_to(workspace)):sha(q) for q in sorted(set(external_files))}
            artifact=a.out.with_suffix('');artifact.mkdir(parents=True,exist_ok=True)
            for name in external_hashes:
                dest=artifact/'external-source'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((workspace/name).read_bytes())
            telemetry=Monitor(os.getpid(),16,include_children=a.method=='pyg')
            def collect():
                try:
                    while not stop.is_set():samples.append(telemetry.read());stop.wait(.1)
                except BaseException:errors.append(traceback.format_exc())
            thread=threading.Thread(target=collect,daemon=True);thread.start()
            result.update(status='running',source_sha256=hashes,external_source_sha256=external_hashes,
                weights_sha256=sha(weights),preparation_seconds=time.monotonic()-started-adapter_init_seconds,
                logical_cpu_ids=list(cpu_ids()),
                software=dict(torch=torch.__version__,dgl=dgl.__version__,cuda=torch.version.cuda),device=torch.cuda.get_device_name(),
                dataset_identity=data.identity(),offline_policy_seconds=0.,offline_samples=0,
                timing_contract='All epochs useful, no warmup reset/exclusion. Net includes optimizer/loader initialization, root permutations, capacity/affinity changes, cache rebuild and training. Common data/import/parity preparation and logging separate.',
                resource_contract='Identical helper-core trace, main CPU15 and bookkeeping CPU14; identical available feature-byte cap, ballast=(known ceiling-current cap). PyG/SALIENT do not add an unsupported GPU cache. No real co-tenant compute claimed.')
            seed(0);init=time.monotonic();optimizer=torch.optim.Adam(model.parameters(),lr=.003)
            if trainer is not None:trainer.opt=optimizer
            result['init_seconds']=time.monotonic()-init+adapter_init_seconds
            result['adapter_init_seconds']=adapter_init_seconds;save(a.out,result)
            ballast=None;previous_cap=None;workers=[]
            with torch.autograd.set_multithreading_enabled(False):
                for epoch,phase in enumerate(phases):
                    start=time.monotonic();current_cores=phase['cores'];cap=phase['feature_gib']
                    helpers=helper_affinity(current_cores,[w.pid for w in workers],sampler_tids if a.method.startswith('salient') else ())
                    roots=roots_for(data,a.root_seed+epoch*7919,a.max_batches);expected=math.ceil(roots.numel()/1024)
                    move_start=time.monotonic();wanted=a.fixed_cache_gib if a.fixed_cache_gib is not None else cap
                    if previous_cap!=cap:
                        ballast=None
                    cache_changed=a.method=='dgl-uva' and previous_cap is not None and wanted!=previous_wanted
                    if a.method=='dgl-uva':
                        iterator=None;loader=None;gc.collect();torch.cuda.synchronize()
                        if cache_changed:
                            # Version-pinned cache lifecycle adapter, not a replacement policy.
                            cache=None
                            data.graph._gpu_caches['node'].clear();data.graph._gpu_caches['edge'].clear()
                            data.graph._gpu_caches={'node':{},'edge':{}}
                        if previous_cap!=cap or cache_changed:torch.cuda.empty_cache()
                        rows=min(data.n,int(wanted*2**30)//(data.width*4))
                        loader=dgl.dataloading.DataLoader(data.graph,roots,sampler,batch_size=1024,shuffle=False,drop_last=False,
                            device='cuda',num_workers=0,use_uva=True,gpu_cache={'node':{'x':rows}} if rows else None)
                        caches=data.graph._gpu_caches['node'];cache=list(caches.values())[0][0] if caches else None
                        cache_info=dict(policy='official demand-populated FP32 GPUCache' if rows else 'official UVA without GPUCache',requested_value_bytes=rows*data.width*4,
                            rows=rows,reset=cache_changed,queries_before=cache.total_queries if cache else 0,misses_before=cache.total_miss if cache else 0)
                    elif a.method=='pyg':
                        if a.pyg_workers=='phase' and loader.num_workers!=current_cores:
                            iterator=None
                            if loader._iterator is not None:loader._iterator._shutdown_workers()
                            workers=[];loader=make_pyg_loader(current_cores)
                        shared_roots.copy_(roots)
                        cache_info=dict(policy='public CPU '+a.pyg_sampler+' loader; no GPU feature cache',
                            requested_value_bytes=0,loader_workers=loader.num_workers,worker_mode=a.pyg_workers)
                    else:loader.idx=roots;loader.num_threads=current_cores;seen_ranges.clear();cache_info=dict(policy='author CPU FastSampler + pinned transfer; no GPU feature cache',requested_value_bytes=0)
                    if previous_cap!=cap:
                        ballast=torch.empty(int((a.feature_ceiling_gib-cap)*2**30),dtype=torch.uint8,device='cuda')
                    torch.cuda.synchronize();migration_seconds=time.monotonic()-move_start
                    previous_cap=cap;previous_wanted=wanted
                    torch.cuda.reset_peak_memory_stats();losses=[];seen=[];count=batches=0
                    if a.method=='salient-native':
                        def train_core(network,batch):
                            output=network(batch.adjs,batch.x)
                            loss=torch.nn.functional.cross_entropy(output,batch.y.reshape(-1));loss.backward()
                            seen_ranges.append((int(batch.idx_range.start),int(batch.idx_range.stop)))
                            losses.append(loss.detach());return loss
                        iterator=DevicePrefetcher([torch.device('cuda:0')],iter(native_loader))
                        serial_train(model,train_core,iterator,optimizer,None);torch.cuda.synchronize()
                        expected_ranges=[(i,min(i+1024,roots.numel())) for i in range(0,roots.numel(),1024)]
                        assert sorted(seen_ranges)==expected_ranges
                        count=sum(stop-first for first,stop in seen_ranges);batches=len(seen_ranges)
                        root_order_preserved=seen_ranges==expected_ranges
                        helpers=helper_affinity(current_cores,sampler_tids=sampler_tids) or native_helper_records
                        iterator=None
                    elif trainer is not None:
                        def loss_fn(prediction,y):
                            loss=torch.nn.functional.cross_entropy(prediction,y);losses.append(loss.detach());return loss
                        trainer.loss_fn=loss_fn;trainer.train_one_epoch();torch.cuda.synchronize()
                        expected_ranges=[(i,min(i+1024,roots.numel())) for i in range(0,roots.numel(),1024)]
                        assert sorted(seen_ranges)==expected_ranges
                        count=sum(stop-first for first,stop in seen_ranges);batches=len(seen_ranges)
                        root_order_preserved=seen_ranges==expected_ranges
                        trainer.cpu_it=None;trainer.gpu_it=None
                        helpers=helper_affinity(current_cores,sampler_tids=sampler_tids)
                    else:
                        previous=os.sched_getaffinity(0);os.sched_setaffinity(0,set(cpu_ids()[:current_cores]))
                        try:iterator=iter(loader)
                        finally:os.sched_setaffinity(0,previous)
                        if a.method=='pyg':
                            workers=list(loader._iterator._workers)
                            helpers=helper_affinity(current_cores,[w.pid for w in workers])
                        else:helper_affinity(current_cores)
                        for batch in iterator:
                            if a.method=='pyg':
                                size,ids,adjs,x,y=batch;seen.append(ids[:size].clone())
                                adjs=[adj.to('cuda',non_blocking=True) for adj in adjs];x=x.to('cuda',non_blocking=True);y=y.to('cuda',non_blocking=True)
                            else:
                                _,ids,adjs=batch;size=ids.numel();seen.append(ids.detach())
                                x=adjs[0].srcdata['x'];y=adjs[-1].dstdata['y']
                            loss=torch.nn.functional.cross_entropy(model(adjs,x),y.reshape(-1))
                            optimizer.zero_grad();loss.backward();optimizer.step()
                            losses.append(loss.detach());count+=size;batches+=1
                        torch.cuda.synchronize();root_order_preserved=torch.equal(torch.cat(seen).cpu(),roots)
                        assert root_order_preserved
                    end=time.monotonic();values=torch.stack(losses).cpu()
                    assert count==roots.numel() and batches==expected and values.numel()==expected and torch.isfinite(values).all()
                    adam=sorted(set(int(s['step']) for s in optimizer.state.values()));assert adam==[(epoch+1)*expected]
                    row=dict(epoch=epoch,cores=current_cores,feature_gib=cap,seconds=end-start,start_monotonic=start,end_monotonic=end,
                        migration_seconds=migration_seconds,cache=cache_info,ballast_bytes=ballast.numel(),helper_affinity=helpers,
                        nodes=count,batches=batches,roots_sha256=tensor_sha(roots),root_membership_verified=True,root_order_preserved=root_order_preserved,
                        adam_steps=adam,mean_loss=float(values.mean()),losses=values.tolist(),gpu_peak_allocated=torch.cuda.max_memory_allocated(),
                        gpu_peak_reserved=torch.cuda.max_memory_reserved(),resource_samples=[s for s in samples if s and start<=s['monotonic']<=end])
                    if a.method.startswith('salient'):row['sampled_ranges']=list(seen_ranges)
                    if a.method=='dgl-uva' and cache is not None:row['cache'].update(queries_after=cache.total_queries,misses_after=cache.total_miss)
                    result['epochs'].append(row);save(a.out,result)
                    print(json.dumps({k:row[k] for k in ('epoch','cores','feature_gib','seconds','batches','root_order_preserved')}),flush=True)
            result['net_seconds']=result['init_seconds']+sum(e['seconds'] for e in result['epochs'])
            if a.method in ('pyg','salient-native'):
                with torch.no_grad():
                    for _,(left,right) in parameter_pairs(native,model):left.copy_(right)
            checkpoint=a.out.with_suffix('.pt');torch.save({k:v.detach().cpu() for k,v in native.state_dict().items()},checkpoint)
            result.update(final_checkpoint=str(checkpoint),final_checkpoint_sha256=sha(checkpoint))
            if workers:loader._iterator._shutdown_workers()
            if errors:raise RuntimeError(errors[0])
            assert all(sha(workspace/name)==digest for name,digest in external_hashes.items())
            result.update(status='complete',source_changed_during_run=hashes!=source_hashes());save(a.out,result)
        except BaseException:
            result.update(status='failed',error=traceback.format_exc());save(a.out,result);raise
        finally:
            stop.set()
            if thread is not None:thread.join(timeout=5)
            if telemetry is not None:telemetry.close()
            if loader is not None and a.method=='pyg' and loader._iterator is not None:loader._iterator._shutdown_workers()
            iterator=loader=trainer=None;gc.collect()
            if data is not None:
                data.graph.ndata.clear()
                if hasattr(data.graph,'_gpu_caches'):data.graph._gpu_caches={'node':{},'edge':{}}
                data.close()


if __name__=='__main__':main()
