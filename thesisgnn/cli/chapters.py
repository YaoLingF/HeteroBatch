"""Fixed-supply C2/C3 factorials and paired real-label PA learning curves."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import shutil
import time
import traceback

from thesisgnn.utils.common import before_import,save,seed,make_model,roots_for,source_hashes,sha,tensor_sha,affinity_main,release_file_cache,MODELS


def variants(task,kind,cache_modes=('off','future')):
    if task in ('c2','c2-quality'):
        # Quality attribution holds computation native for every C2 arm.
        # This prevents the old GAT fusion candidate from being mistaken for
        # an effect of correlated sampling or cache admission.
        backend='native' if task=='c2-quality' else {'sage':'direct','gcn':'guarded','gat':'fast'}[kind]
        return [dict(name=f'W{w}-{cache}',backend=backend,pool=False,window=w,cache=cache)
            for w in (1,16) for cache in cache_modes]
    if task=='quality':
        return [dict(name='native',backend='native',pool=False,window=1,cache='off'),
            dict(name='optimized',backend='fast' if kind=='gat' else 'guarded' if kind=='gcn' else 'native',
                pool=kind!='gat',window=1,cache='off')]
    values=[dict(name='native',backend='native',pool=False,window=1,cache='off'),
        dict(name='pool',backend='native',pool=True,window=1,cache='off')]
    if kind=='sage':values.append(dict(name='direct',backend='direct',pool=False,window=1,cache='off'))
    else:
        backend='guarded' if kind=='gcn' else 'fast'
        values.extend(dict(name=backend+('-pool' if pool else ''),backend=backend,pool=pool,window=1,cache='off') for pool in (False,True))
    return values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=('c2','c2-quality','compute','quality'),required=True)
    p.add_argument('--dataset',choices=('ogbn-papers100M','uk','twitter'),required=True)
    p.add_argument('--model',choices=('sage','gcn','gat'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--cache-gib',type=float,default=15.)
    p.add_argument('--root-seed',type=int,default=9137)
    p.add_argument('--max-batches',type=int,default=0)
    p.add_argument('--pool-reclaim',action='store_true',help='Add separate compute arms reclaiming idle fallback inputs')
    p.add_argument('--gat-normalizer',action='store_true',help='Explicit normalization-only GAT candidate; native weighted aggregation retained')
    p.add_argument('--variants',nargs='+',help='Explicit subset of generated variant names, for mechanism screens')
    p.add_argument('--c2-cache-modes',nargs='+',choices=('off','future','all'),default=['off','future'],
        help='C2 admission ablation: all keeps observed counts/replacement but admits every eligible cold row')
    p.add_argument('--variant-order',choices=('reverse','cyclic'),default='reverse',
        help='Reverse keeps historical order; cyclic balances positions for three admission arms/repeats')
    a=p.parse_args()
    quality_task=a.task in ('quality','c2-quality')
    c2_task=a.task in ('c2','c2-quality')
    if a.out.exists():p.error('Output exists')
    if a.epochs<2 or a.repeats<1:p.error('Invalid epochs/repeats')
    if quality_task and a.dataset!='ogbn-papers100M':p.error('Real-label quality uses PA')
    if a.pool_reclaim and a.task!='compute':p.error('Reclaim is a compute experiment, not yet a quality/default change')
    if a.gat_normalizer and (a.model!='gat' or c2_task):p.error('Normalizer qualification is GAT compute/quality only')
    if len(set(a.c2_cache_modes))!=len(a.c2_cache_modes):p.error('Duplicated C2 cache mode')
    if not c2_task and a.c2_cache_modes!=['off','future']:p.error('Cache-mode selection is a C2 experiment')
    requested=variants(a.task,a.model,a.c2_cache_modes)
    if a.gat_normalizer:
        if a.task=='quality':
            requested=[dict(v,backend='native',model_variant='normalizer') if v['name']=='optimized' else v for v in requested]
        else:requested.append(dict(name='normalizer',backend='native',model_variant='normalizer',pool=False,window=1,cache='off'))
    if a.pool_reclaim:requested += [dict(v,name=v['name']+'-reclaim',reclaim=True) for v in requested if v['pool']]
    if a.variants:
        if len(set(a.variants))!=len(a.variants) or not set(a.variants)<={v['name'] for v in requested}:p.error('Invalid variant subset')
        requested=[v for v in requested if v['name'] in a.variants]
    before_import()
    from thesisgnn.utils.ffi import install
    install()
    from thesisgnn.utils.resource_lock import exclusive_resources
    x=dict(status='waiting',pid=os.getpid(),config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},arms=[])
    save(a.out,x)
    with exclusive_resources('chapters-'+a.task+'-'+a.dataset+'-'+a.model):
        data=rt=None
        try:
            import numpy as np
            import torch
            import dgl
            from thesisgnn.paths import ROOT
            from thesisgnn.data.dataset import Dataset,HostRegistration
            from thesisgnn.data.registration import pin_graph_readonly
            from thesisgnn.sampling.gpu import build_features
            from thesisgnn.supply.cache import configure_reservation
            from thesisgnn.runtime.continual import Runtime
            from thesisgnn.compute.sparse import SparseModel
            from thesisgnn.compute.attention import create_model,extension
            from thesisgnn.compute.owned_gcn import install as owned
            from thesisgnn.models.factory import dgl_model
            from thesisgnn.scheduling.configuration import Configuration
            torch.set_num_threads(1);torch.set_num_interop_threads(1);seed(0)
            hashes=source_hashes();x.update(status='preparing',source_sha256=hashes);save(a.out,x)
            prep=time.monotonic();release_file_cache(a.dataset)
            if a.gat_normalizer:
                from thesisgnn.kernels.build import extension as build_extension
                build_extension('attention_normalizer')
            data=Dataset(a.dataset);data.prefault()
            data.owners.extend([pin_graph_readonly(data.graph),HostRegistration([data.x])])
            features=build_features(data,a.cache_gib,2.)
            reference,weight_path=make_model(a.model,data.width,data.classes,a.dataset)
            canonical=copy.deepcopy(reference.state_dict());del reference
            valid=torch.from_numpy(np.load(data.path/'valid_idx.npy').copy()).long().pin_memory() if quality_task else None
            artifact=a.out.with_suffix('');artifact.mkdir(parents=True,exist_ok=True)
            for name in hashes:
                target=artifact/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
            configuration=Configuration()
            x.update(status='running',preparation_seconds=time.monotonic()-prep,feature_cache=features.description,
                weights_sha256=sha(weight_path),device=torch.cuda.get_device_name(),
                supply=dict(alpha=0.,rho=0.,helper_cores=14,sample_cores=12,gather_cores=2),
                contract='Fixed CPU sampling/UVA supply. Performance: one warm-up then weight/Adam reset; quality: all epochs committed, no warm-up discard.',
                quality_contract=dict(real_labels=True,validation_nodes=int(valid.numel()),
                    common_independent_evaluation=True,training_epochs_committed=True,
                    C3_disabled=a.task=='c2-quality') if quality_task else None)
            save(a.out,x);affinity_main();dgl.utils.set_num_threads(1)
            trials=list(a.seeds) if quality_task else list(range(a.repeats))
            with torch.autograd.set_multithreading_enabled(False):
                for trial_index,trial in enumerate(trials):
                    init_seed=trial if quality_task else 0
                    if init_seed:
                        seed(init_seed);temporary=dgl_model(a.model,data.width,MODELS[a.model],data.classes)
                        initial=copy.deepcopy(temporary.state_dict());del temporary
                    else:initial=canonical
                    choices=list(requested)
                    if a.variant_order=='cyclic':
                        offset=trial_index%len(choices);choices=choices[offset:]+choices[:offset]
                    elif trial%2:choices=list(reversed(choices))
                    for choice in choices:
                        reservation=configure_reservation(features,256 if choice['cache']!='off' else 0) if c2_task else {}
                        native,_=make_model(a.model,data.width,data.classes,a.dataset);native.load_state_dict(initial);native.train()
                        if choice.get('model_variant')=='normalizer':
                            from thesisgnn.compute.attention_normalizer import create_model as normalization_model
                            model=normalization_model(native)
                        elif choice['backend']=='fast':extension();model=create_model(native)
                        elif choice['backend']=='direct':model=SparseModel(native,a.model)
                        elif choice['backend']=='guarded':model=owned(native)
                        else:model=native
                        rt=Runtime(data.graph,features,sample_workers=12,gpu_slots=3,train_ahead=2,cold_allocation='locality',
                            coupling_window=choice['window'],cache_mode=choice['cache'],cache_backend='device',
                            pool_inputs=choice['pool'],reclaim_private_inputs=choice.get('reclaim',False),
                            backend=choice['backend'],model_kind=a.model)
                        optimizer=torch.optim.Adam(native.parameters(),lr=.003)
                        arm=dict(status='running',variant=choice,trial=trial,training_seed=init_seed,
                            initial_parameters_sha256={k:tensor_sha(v) for k,v in initial.items()},reservation=reservation,epochs=[])
                        x['arms'].append(arm);started=time.monotonic()
                        for epoch in range(a.epochs):
                            if not quality_task and epoch==1:
                                native.load_state_dict(initial);optimizer=torch.optim.Adam(native.parameters(),lr=.003)
                            seed(init_seed*1000+epoch)
                            roots=roots_for(data,a.root_seed+trial*1009+epoch*7919,a.max_batches)
                            tick=time.monotonic();rt.clear_cache()
                            if rt.pool_inputs:rt.input_pool.reset()
                            row=rt.segment(model,optimizer,roots,epoch,0,configuration,14)
                            if rt.device_cache is not None:rt.device_cache.collect()
                            row['runtime_seconds']=row['seconds'];row['seconds']=time.monotonic()-tick
                            row['start_monotonic']=tick;row['end_monotonic']=time.monotonic()
                            row['cache_boundary_seconds']=row['seconds']-row['runtime_seconds']
                            row['input_pool_batches']=sum(bool(r.get('input_pool')) for r in row['records'])
                            row['private_input_retained_bytes']=sum(s.x.numel()*s.x.element_size() for s in rt.slots if s.x is not None)
                            row['private_reclaim_events']=sum(r.get('private_input_released_bytes',0)>0 for r in row['records'])
                            row['sum_private_released_bytes']=sum(r.get('private_input_released_bytes',0) for r in row['records'])
                            # A repeated release sum is allocator traffic, not
                            # simultaneous memory saved; peak remains separate.
                            row['input_pool_capacity_bytes']=0 if rt.input_pool.buffer is None else rt.input_pool.buffer.numel()*rt.input_pool.buffer.element_size()
                            if choice['pool'] and row['batches']>32:
                                assert row['input_pool_batches']>1,'Input donation was never reused'
                            expected=(epoch+1 if quality_task else max(1,epoch))*len(roots.split(1024))
                            steps=sorted(set(int(s['step']) for s in optimizer.state.values()));assert steps==[expected],steps
                            row.update(roots_sha256=tensor_sha(roots),adam_steps=steps,
                                mean_loss=sum(r['loss']*r['nodes'] for r in row['records'])/row['nodes'])
                            if quality_task:
                                if c2_task:
                                    effective_keys=[r['coupled_seed'] for r in row['records'] if 'coupled_seed' in r]
                                    row['keyed_sampler_batches']=len(effective_keys)
                                    row['effective_sampler_keys_sha256']=tensor_sha(torch.tensor(effective_keys,dtype=torch.int64))
                                    row['effective_sampler_unique_keys']=len(set(effective_keys))
                                    row['observed_coupling_windows']=sorted({r['coupling_window'] for r in row['records']})
                                    row['device_cache_batches']=sum('cache_hits' in r for r in row['records'])
                                    row['dynamic_cache']={k:sum(r.get(k,0) for r in row['records'])
                                        for k in ('cache_hits','cache_uva_misses','cache_admitted')}
                                    row['dynamic_cache_metadata_bytes']=0 if rt.device_cache is None else sum(
                                        t.numel()*t.element_size() for t in
                                        (rt.device_cache.tags,rt.device_cache.ages,rt.device_cache.locks))
                                rt.batch_offset=0;quality=rt.evaluate(native,valid);quality.pop('predictions')
                                row['validation']=quality
                                # Preserve per-batch loss/work/keys without retaining
                                # twenty full copies of every scheduling dictionary.
                                row['losses']=[r['loss'] for r in row['records']]
                                row['sampled_edges']=sum(r['sampled_edges'] for r in row['records'])
                                row['input_nodes']=sum(r['input_nodes'] for r in row['records'])
                                row['sampler_keys_sha256']=tensor_sha(torch.tensor([r['sample_seed'] for r in row['records']]))
                                row.pop('records')
                            arm['epochs'].append(row)
                            print(json.dumps(dict(task=a.task,model=a.model,variant=choice['name'],trial=trial,epoch=epoch,
                                seconds=row['seconds'],loss=row['mean_loss'],accuracy=row.get('validation',{}).get('accuracy'))),flush=True)
                            save(a.out,x)
                        timed=arm['epochs'] if quality_task else arm['epochs'][1:]
                        arm.update(status='complete',full_seconds=time.monotonic()-started,
                            mean_epoch_seconds=sum(r['seconds'] for r in timed)/len(timed),
                            peak_allocated=max(r['gpu_peak_allocated'] for r in timed),peak_reserved=max(r['gpu_peak_reserved'] for r in timed))
                        if choice.get('model_variant')=='normalizer':
                            arm['normalizer_invocations']=model.normalizer_invocations
                            assert arm['normalizer_invocations']==3*sum(e['batches'] for e in arm['epochs']),'Normalizer path did not execute each layer/batch'
                        if quality_task:torch.save(native.state_dict(),artifact/(choice['name']+f'-seed{init_seed}.pt'))
                        rt.close();rt=None;del model,native,optimizer;gc.collect();torch.cuda.empty_cache();save(a.out,x)
            x.update(status='complete',source_changed_during_run=hashes!=source_hashes());save(a.out,x)
        except BaseException:
            x.update(status='failed',error=traceback.format_exc());save(a.out,x);raise
        finally:
            if rt is not None:rt.close()
            if data is not None:data.close()


if __name__=='__main__':main()
