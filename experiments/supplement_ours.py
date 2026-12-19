"""Supplement-only chapter switches and fanouts on the unchanged training runtime.

Derived from thesisgnn/cli/adaptive.py; baseline, C1, and C1+C2 all use native
model computation. The full profile adds the existing C3 implementations.
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
import traceback
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.supplement_protocol import profile_spec

from thesisgnn.paths import ROOT
from thesisgnn.utils.common import before_import,save,seed,make_model,roots_for,source_hashes,tensor_sha,sha,affinity_main,release_file_cache


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('uk','ogbn-papers100M','twitter'),required=True)
    p.add_argument('--model',choices=('sage','gcn','gat'),default='sage')
    p.add_argument('--profile',choices=('base','c1','c1-c2','full'),required=True)
    p.add_argument('--fanouts',nargs=3,type=int,default=[15,10,5],help='Sample from roots outwards, one value per hop')
    p.add_argument('--trace',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--feature-ceiling-gib',type=float,default=12.,help='Known maximum reservation, independent of future phases')
    p.add_argument('--window',type=int,default=32)
    p.add_argument('--lookahead',type=int,choices=(8,16,32),default=32)
    p.add_argument('--score-discard',type=int,default=0,help='Tail-score surrogate; full wall time is still the reported net cost')
    p.add_argument('--training-gaps',action='store_true',help='Record intervals on the training CUDA stream; these are not whole-device idle time')
    p.add_argument('--rollout-windows',type=int,default=8)
    p.add_argument('--gradient-steps',type=int,default=8)
    p.add_argument('--execution-space',choices=('partitioned','shared'),default='partitioned',
        help='Shared:5 alpha values x3 rho values x4 live CPU placements, common to every controller')
    p.add_argument('--stage-mode',choices=('legacy','reference','ahead','aux','ahead-aux'),default='legacy',
        help='Experimental direct-SAGE 2x2: bounded metadata preparation ahead and auxiliary first aggregation')
    p.add_argument('--stage-modes',nargs='+',choices=('reference','ahead','aux','ahead-aux'),
        help='Compare experimental modes with one common data preparation; each arm starts with fresh model/policy/Adam')
    p.add_argument('--trace-stage-events',action='store_true',
        help='Diagnostic event envelopes; requires a finite max-batches run and experimental stage mode')
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--root-seed',type=int,default=20611)
    p.add_argument('--policy-seed',type=int,default=53)
    p.add_argument('--max-batches',type=int,default=0,help='Diagnostic only; 0 uses full epochs')
    p.add_argument('--validate',action='store_true',help='PA complete official validation after each controller')
    p.add_argument('--dynamic-mib',type=float,default=256.,help='Joint C2 value reservation inside the current feature capacity')
    a=p.parse_args()
    if any(k<1 for k in a.fanouts):p.error('Three positive root-to-outer fanouts are required')
    spec=profile_spec(a.profile,a.model,a.dynamic_mib)
    a.controllers=[spec['controller']]
    a.execution_space='shared'
    a.joint_chapters=True  # Common infrastructure; actual switches are recorded separately.
    a.dynamic_mib=spec['dynamic_mib']
    if not math.isfinite(a.dynamic_mib) or a.dynamic_mib<0:p.error('Joint reservation must be finite and positive')
    if a.joint_chapters and (a.execution_space!='shared' or a.stage_mode!='legacy' or a.stage_modes):
        p.error('The joint chapter path uses the shared, ordinary ordered runtime')
    if a.out.exists():p.error('Output exists')
    if a.window<2 or min(a.rollout_windows,a.gradient_steps,a.repeats)<1 or a.max_batches<0:p.error('Invalid run budget')
    if not 0<=a.score_discard<a.window or a.score_discard and a.lookahead>a.score_discard:p.error('Score prefix must cover the old admission horizon')
    if a.validate and a.dataset!='ogbn-papers100M':p.error('Use PA for real-label validation')
    if a.stage_modes and (a.stage_mode!='legacy' or len(set(a.stage_modes))!=len(a.stage_modes)):
        p.error('Choose unique stage-modes or a single stage-mode')
    stage_modes=a.stage_modes or [a.stage_mode]
    if any(mode!='legacy' for mode in stage_modes) and (a.model!='sage' or a.execution_space!='shared'):
        p.error('Stage prototype is initially qualified only for direct SAGE in the shared space')
    if a.trace_stage_events and ('legacy' in stage_modes or not a.max_batches):
        p.error('Stage tracing is diagnostic: choose an experimental stage mode and finite max-batches')
    raw_trace=a.trace.read_bytes();trace=json.loads(raw_trace);phases=trace['phases']
    if not phases or any(not isinstance(s['cores'],int) or not 2<=s['cores']<=14 or not math.isfinite(s['feature_gib']) or s['feature_gib']<0 for s in phases):p.error('Invalid resource trace')
    if not math.isfinite(a.feature_ceiling_gib) or a.feature_ceiling_gib<max(s['feature_gib'] for s in phases):p.error('Trace exceeds known ceiling')
    choices={'fixed-cpu','fixed-gpu','fixed-mixed','threshold','random','linucb','linucb-physical','linucb-memory','ppo','ppo-myopic','ppo-physical','ppo-ridge','ppo-value-fast','ppo-vector','ppo-wide','ppo-resource','ppo-resource-threaded','ppo-resource-overlap','ppo-no-generation','ppo-no-cache'}
    progressive={'ppo-resource-progressive','linucb-memory-progressive','random-progressive'}
    resource_ablations={'ppo-resource-no-generation','ppo-resource-no-cache','ppo-resource-frozen'}
    choices|=progressive|resource_ablations
    if a.execution_space=='shared':choices|={'fixed-cpu-shared','fixed-quarter-shared','fixed-half-shared','threshold-shared'}
    action_count=60 if a.execution_space=='shared' else 25
    if len(set(a.controllers))!=len(a.controllers) or any(c not in choices and not (c.startswith('fixed:') and c[6:].isdigit() and int(c[6:])<action_count) for c in a.controllers):p.error('Invalid or duplicated controller')
    if a.execution_space!='shared' and any(c in progressive|resource_ablations or c in ('ppo-physical','linucb-physical','linucb-memory','ppo-vector','ppo-wide','ppo-resource','ppo-resource-threaded','ppo-resource-overlap') for c in a.controllers):
        p.error('Physical representation is currently qualified only for the shared execution space')
    if a.lookahead>a.window and any(c in ('ppo-resource-threaded','ppo-resource-overlap') for c in a.controllers):
        p.error('Deferred learning requires the admission horizon not to exceed a control window')
    a.backend=spec['backend']
    before_import()
    from thesisgnn.utils.ffi import install
    install()
    from thesisgnn.utils.resource_lock import exclusive_resources
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    result=dict(status='waiting',pid=os.getpid(),config=config,trace=trace,trace_sha256=hashlib.sha256(raw_trace).hexdigest(),arms=[])
    save(a.out,result);data=cache=rt=telemetry=thread=controller=None;stop=threading.Event();samples=[];monitor_errors=[]
    with exclusive_resources('adaptive-'+a.dataset+'-'+a.model):
        try:
            import numpy as np
            import torch
            import dgl
            from thesisgnn.data.dataset import Dataset,HostRegistration
            from thesisgnn.data.registration import pin_graph_readonly
            from thesisgnn.supply.elastic import ElasticFeatureCache
            from thesisgnn.compute.sparse import SparseModel
            from thesisgnn.compute.owned_gcn import install as owned
            from thesisgnn.runtime.adaptive import Runtime
            if a.execution_space=='shared':from thesisgnn.runtime.shared import Runtime
            if a.joint_chapters:
                from thesisgnn.supply.joint import JointFeatureCache as ElasticFeatureCache
                from thesisgnn.runtime.joint import Runtime
            from thesisgnn.scheduling.configuration import action_space,shared_action_space,Configuration
            from thesisgnn.scheduling.adaptive_controls import Controller
            from thesisgnn.scheduling.trajectory_ppo import STATE_NAMES
            from thesisgnn.utils.monitor import Monitor
            torch.set_num_threads(1);torch.set_num_interop_threads(1);seed(0)
            hashes=source_hashes();result.update(status='preparing',source_sha256=hashes,source_root=str(ROOT));save(a.out,result)
            begin=time.monotonic();preparation_phases={};phase_start=begin
            def mark_preparation(name):
                nonlocal phase_start
                now=time.monotonic();preparation_phases[name]=now-phase_start;phase_start=now
            release_file_cache(a.dataset);mark_preparation('file_cache_advice')
            data=Dataset(a.dataset);mark_preparation('dataset_and_graph')
            data.prefault();mark_preparation('prefault')
            data.owners.append(pin_graph_readonly(data.graph));mark_preparation('topology_registration')
            data.owners.append(HostRegistration([data.x]));mark_preparation('feature_registration')
            cache=ElasticFeatureCache.from_dataset(data,a.feature_ceiling_gib,2.,True);features=cache.features
            if a.joint_chapters:
                cache.requested_dynamic_mib=a.dynamic_mib
                cache.description['dynamic_mib']=a.dynamic_mib
            mark_preparation('feature_store')
            native,weights=make_model(a.model,data.width,data.classes,a.dataset);initial=copy.deepcopy(native.state_dict())
            model=SparseModel(native,'sage') if a.backend=='direct' else owned(native) if a.backend=='guarded' else native
            if spec['gat_normalizer']:
                from thesisgnn.compute.attention_normalizer import create_model
                from thesisgnn.kernels.build import extension
                extension('attention_normalizer')
                model=create_model(native)
            actions=shared_action_space() if a.execution_space=='shared' else action_space(a.model,a.backend)
            assert len(actions)==action_count
            valid=torch.from_numpy(np.load(data.path/'valid_idx.npy').copy()).long().pin_memory() if a.validate else None
            artifact=a.out.with_suffix('');artifact.mkdir(parents=True,exist_ok=True)
            affinity_main();dgl.utils.set_num_threads(1)
            mark_preparation('model_and_bookkeeping')
            def new_runtime(stage_mode=stage_modes[0]):
                runtime_class=Runtime
                if stage_mode!='legacy':
                    from thesisgnn.runtime.staged import Runtime as runtime_class
                stage_options=dict(stage_mode=stage_mode,trace_stage_events=a.trace_stage_events) if stage_mode!='legacy' else {}
                joint=dict(coupling_window=spec['coupling_window'],cache_mode=spec['cache_mode'],
                    pool_inputs=spec['pool_inputs'],reclaim_private_inputs=spec['private_reclaim'])
                return runtime_class(data.graph,features,fanouts=a.fanouts,sample_workers=12,gpu_slots=3,train_ahead=2,cold_allocation='locality',
                    **joint,backend=a.backend,model_kind=a.model,**stage_options)
            # Build/import common extensions before any measured arm. This
            # initializes infrastructure only; no model or policy batch runs.
            rt=new_runtime();rt.close();rt=None
            mark_preparation('runtime_extensions')
            telemetry=Monitor(os.getpid(),16)
            def collect():
                try:
                    while not stop.is_set():samples.append(telemetry.read());stop.wait(.1)
                except BaseException:monitor_errors.append(traceback.format_exc())
            thread=threading.Thread(target=collect,daemon=True);thread.start()
            preparation_end=time.monotonic();preparation_phases['monitor_and_misc']=preparation_end-phase_start
            assert abs(math.fsum(preparation_phases.values())-(preparation_end-begin))<1e-6
            from thesisgnn.kernels.build import extension_events
            result.update(status='running',preparation_seconds=preparation_end-begin,
                preparation_phases=preparation_phases,extension_preparation=extension_events(),
                preparation_phase_contract='Outer routine wall times partition preparation exactly; mirror and extension breakdowns are nested, not additive. Asynchronous work can complete later; these are not physical traffic or pure kernel times.',
                dataset_identity=data.identity(),mirror=cache.description,
                feature_cache_constants=dict(label_bytes=features.description['label_bytes'],map_bytes=features.description['map_bytes'],
                    adjacency_cache_bytes=features.description['adjacency_cache_bytes']),
                weights_sha256=sha(weights),device=torch.cuda.get_device_name(),torch_version=torch.__version__,dgl_version=dgl.__version__,
                actions=[c.record() for c in actions],state_names=STATE_NAMES,offline_policy_seconds=0.,offline_samples=0,
                timing_contract='Net sums actual training epochs (including initial cache load, migrations, root prep and decision/update time), controller/runtime initialization and terminal update; result writing, validation, and final teardown measured separately. Common data/mirror preparation reported once.',
                resource_contract='Observed helper affinity and physical feature-value cache with equal reservation; labels/adjacency fixed. No future phases passed to controllers. No co-tenant compute claimed.')
            result['reward_contract']='Full useful-work window wall time' if not a.score_discard else 'Only completion intervals after the discarded admission prefix; a learning surrogate. All work, migration, and update costs remain in net_seconds.'
            result['chapter_configuration']=spec
            result['fanout_contract']='Root-to-outer hop order; DGL/DUCATI receive the reversed layer list.'
            result['joint_chapters']=dict(c1=spec['c1'],c2=spec['c2'],c3=spec['c3'],
                compute_backend=spec['backend'],dynamic_mib=spec['dynamic_mib'])
            result['ablation_contract']='All three cumulative levels disable C3. Base keeps the common native C++ sampler/UVA/pipeline and fixed CPU sampling plus GPU UVA cold supply. C1 changes only the controller. C2 adds W16 CPU sampling and reference-aware admission under the same value capacity.'
            result['logging_contract']='Per-epoch progress writes only the current arm; completed arms are written to the main result after teardown. Logging is outside intrinsic net_seconds and retained in observed arm wall time.'
            save(a.out,result)
            with torch.autograd.set_multithreading_enabled(False):
                for repeat in range(a.repeats):
                    scheduled=[(mode,kind) for mode in stage_modes for kind in a.controllers]
                    for stage_mode,kind in scheduled if repeat%2==0 else reversed(scheduled):
                        artifact_name=(stage_mode+'-' if a.stage_modes else '')+kind.replace(':','-')+f'-r{repeat}'
                        arm_start=time.monotonic();native.load_state_dict(initial);native.train();seed(0)
                        model_cpu_rng=torch.get_rng_state();model_cuda_rng=torch.cuda.get_rng_state()
                        if kind in progressive:
                            from thesisgnn.scheduling.progressive import Controller as ProgressiveController
                            controller=ProgressiveController(kind,actions,a.policy_seed+repeat*101,a.rollout_windows,a.gradient_steps)
                        else:controller=Controller(kind,actions,a.policy_seed+repeat*101,a.rollout_windows,a.gradient_steps)
                        assert torch.equal(model_cpu_rng,torch.get_rng_state()),'Policy changed model CPU RNG'
                        assert torch.equal(model_cuda_rng,torch.cuda.get_rng_state()),'Policy changed model CUDA RNG'
                        optimizer=torch.optim.Adam(native.parameters(),lr=.003)
                        rt=new_runtime(stage_mode)
                        assert cache.active_rows==0
                        arm=dict(status='running',controller=kind,stage_mode=stage_mode,repeat=repeat,epochs=[],init_seconds=time.monotonic()-arm_start,
                            offline_samples=0,initial_policy_updates=0,initial_policy_digest=controller.policy.initial_digest if controller.policy else None,
                            model_cpu_rng_sha256=tensor_sha(model_cpu_rng),model_cuda_rng_sha256=tensor_sha(model_cuda_rng),
                            policy_model_rng_isolation_checked=True)
                        result['arms'].append(arm)
                        for epoch,phase in enumerate(phases):
                            start=time.monotonic();move=cache.resize(gib=phase['feature_gib'],runtime=rt)
                            roots=roots_for(data,a.root_seed+repeat*1009+epoch*7919,a.max_batches)
                            row=rt.controlled_epoch(model,optimizer,roots,epoch,actions,controller,phase['cores'],cache.generation,
                                cache.active_rows/max(1,cache.maximum_rows),a.window,cache_changed=move['changed'],
                                terminal=epoch==len(phases)-1,hardware=lambda:(samples[-1] or {}) if samples else {},wall_start=start,
                                lookahead=a.lookahead,score_discard=a.score_discard,record_training_gaps=a.training_gaps)
                            count=(epoch+1)*row['batches'];adam=sorted(set(int(s['step']) for s in optimizer.state.values()))
                            assert adam==[count] and row['nodes']==roots.numel()
                            row.update(fanouts=list(a.fanouts),cores=phase['cores'],feature_gib=phase['feature_gib'],cache_resize=move,
                                roots_sha256=tensor_sha(roots),adam_steps=adam,
                                resource_samples=[s for s in samples if s and start<=s['monotonic']<=row['end_monotonic']],
                                mean_loss=sum(r['loss']*r['nodes'] for r in row['records'])/row['nodes'])
                            arm['epochs'].append(row)
                            print(json.dumps(dict(profile=a.profile,fanouts=a.fanouts,controller=kind,stage_mode=stage_mode,repeat=repeat,epoch=epoch,cores=phase['cores'],feature_gib=phase['feature_gib'],
                                seconds=row['seconds'],cache_seconds=move['seconds'],windows=len(row['windows']),
                                gpu_fraction=sum(r['mode']=='gpu' for r in row['records'])/row['batches'],
                                policy_updates=controller.policy.version if controller.policy else 0)),flush=True)
                            save(artifact/(artifact_name+'-progress.json'),arm)
                        tick=time.monotonic();controller.finish();finish_seconds=time.monotonic()-tick
                        arm.update(net_seconds=arm['init_seconds']+sum(e['seconds'] for e in arm['epochs'])+finish_seconds,
                            observed_wall_including_logging_seconds=time.monotonic()-arm_start,
                            terminal_update_seconds=finish_seconds,online_transitions=controller.observations,
                            updates=controller.policy.updates if controller.policy else [],
                            policy_update_seconds=sum(u['seconds'] for u in controller.policy.updates) if controller.policy else 0.)
                        arm['shared_transitions']=getattr(rt,'shared_transitions',[])
                        if controller.policy:
                            policy_config=getattr(controller.policy,'learner',controller.policy)
                            arm.update(actor_kind=controller.policy.actor_kind,critic_kind=controller.policy.critic_kind,
                                policy_learning_enabled=policy_config.learning_enabled,
                                policy_gamma=policy_config.gamma,policy_generation_state=policy_config.generation_state,
                                policy_cache_state=policy_config.cache_state,
                                critic_online_observations=controller.policy.critic_online_observations,
                                critic_online_fit_seconds=controller.policy.critic_online_fit_seconds,
                                critic_gradient_steps=controller.policy.critic_gradient_steps)
                            assert controller.policy.total_transitions==sum(len(e['windows']) for e in arm['epochs'])
                            arm['final_policy_digest']=controller.policy.digest()
                            if hasattr(controller.policy,'update_intervals'):
                                arm.update(learner_update_intervals=controller.policy.update_intervals,
                                    learner_commit_seconds=controller.policy.commit_seconds,
                                    learner_wait_seconds=controller.policy.wait_seconds,
                                    learner_cpu_ids=list(controller.policy.policy_cpu_ids),
                                    learning_execution='overlap-inflight-only' if controller.overlap_learning else 'threaded-blocking')
                            torch.save(controller.policy.checkpoint(),artifact/(artifact_name+'.pt'))
                        if a.joint_chapters:
                            checkpoint=artifact/(artifact_name+'-model.pt')
                            torch.save({k:v.detach().cpu() for k,v in native.state_dict().items()},checkpoint)
                            arm.update(final_checkpoint=str(checkpoint.resolve()),final_checkpoint_sha256=sha(checkpoint))
                        if valid is not None:
                            rt.configure(Configuration());rt.batch_offset=0
                            metrics=rt.evaluate(native,valid);metrics.pop('predictions');arm['validation']=metrics
                        tick=time.monotonic();controller.close();controller=None;rt.close();rt=None;del optimizer;gc.collect();cache.resize(rows=0)
                        arm.update(status='complete',teardown_seconds=time.monotonic()-tick);save(a.out,result)
            if monitor_errors:raise RuntimeError(monitor_errors[0])
            result.update(status='complete',source_changed_during_run=hashes!=source_hashes());save(a.out,result)
        except BaseException:
            result.update(status='failed',error=traceback.format_exc());save(a.out,result);raise
        finally:
            if controller is not None:controller.close()
            stop.set()
            if thread is not None:thread.join(timeout=5)
            if telemetry is not None:telemetry.close()
            if rt is not None:rt.close()
            if cache is not None:cache.close()
            if data is not None:data.close()


if __name__=='__main__':main()
