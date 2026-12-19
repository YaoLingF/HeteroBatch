"""Frozen, resumable three-graph cumulative ablations and fanout comparisons."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from thesisgnn.paths import WORKSPACE,RESOURCES,data_root
from experiments.joint_protocol import cache_spec,file_sha,write_json,validate_command
from experiments.joint_suite import freeze,environment,external_guards,validate_runtime_dependencies
from experiments.supplement_protocol import METHODS,FANOUTS,metrics,verify_pair


def previous_child_is_running(job):
    pid = job.get('pid')
    if not pid or not job.get('command'):
        return False
    try:
        arguments = (Path('/proc') / str(pid) / 'cmdline').read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return arguments.rstrip(b'\0').split(b'\0') == [os.fsencode(arg) for arg in job['command']]


def record_interrupted_attempts(state):
    unfinished = [job for job in state['jobs'] if job['status'] != 'complete']
    for job in unfinished:
        if previous_child_is_running(job):
            raise RuntimeError(f"Previous child {job['pid']} is still running: {job['name']}")
    if 'error' in state:
        state.setdefault('previous_failures', []).append({
            'pid': state.get('pid'), 'heartbeat': state.get('heartbeat'),
            'error': state.pop('error'),
        })
    for job in unfinished:
        if job['status'] == 'running':
            job.update(status='failed', error='Previous coordinator stopped before recording a result')
            job.setdefault('ended', state.get('heartbeat', time.time()))


def stop_child(child):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if child.poll() is not None:
            return
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=20)
            return
        except subprocess.TimeoutExpired:
            pass
    if child.poll() is None:
        raise RuntimeError(f'Child {child.pid} has not exited after SIGKILL')


def resolve_salient(workspace, resources):
    return workspace/'external/SALIENT_artifact_d89c185/native-build/lib'


def child_command(protocol,case,label,out,max_batches=0):
    workspace=Path(protocol['workspace']);source=Path(protocol['source'])
    ours=case['kind']=='ablation' or label=='ours'
    method='ours' if ours else label
    python=workspace/'envs'/('official' if method in ('salient','dgl-uva') else 'morph')/'bin/python'
    common=['--dataset',case['dataset'],'--model',case['model'],'--trace',case['ours_trace' if ours else 'baseline_trace'],
        '--out',str(out),'--root-seed',str(case['root_seed']),'--fanouts',*[str(v) for v in case['fanouts']]]
    if max_batches:common+=['--max-batches',str(max_batches)]
    if ours:
        return [str(python),'-B',str(source/'experiments/supplement_ours.py'),*common,
            '--profile',label if case['kind']=='ablation' else 'full',
            '--feature-ceiling-gib',str(case['cache']['feature_gib']),
            '--dynamic-mib',str(protocol['dynamic_mib']),'--policy-seed',str(case['policy_seed']),
            '--lookahead','16','--score-discard','16','--training-gaps']
    if method in ('morphgl','ducati'):
        return [str(python),'-B',str(source/'experiments/joint_native_baseline.py'),*common,
            '--method',method,'--workspace-root',str(workspace),'--cache-gib',str(protocol['cache_gib']),
            '--cpu-queue',str(protocol['cpu_queue']),'--gpu-buffer-size',str(protocol['gpu_buffer_size'])]
    command=[str(python),'-B',str(source/'experiments/external_trace.py'),*common,
        '--method','salient-native' if method=='salient' else 'dgl-uva',
        '--workspace-root',str(workspace),'--feature-ceiling-gib',str(protocol['cache_gib'])]
    if method=='salient':
        command+=['--salient-root',protocol['salient_root'],'--salient-extension-dir',protocol['salient_extension_dir'],
            '--salient-queue',str(protocol['cpu_queue'])]
    return command


def make_cases(protocol,out):
    cases=[]
    fanout_only = protocol.get('fanout_only', False)
    fanout_sets = protocol.get('fanout_sets', FANOUTS)
    kinds = ('fanout',) if fanout_only else ('ablation', 'fanout')
    for kind in kinds:
        if kind == 'ablation':
            fanouts = [protocol.get('ablation_fanouts', (15, 10, 5))]
        elif fanout_only:
            fanouts = tuple(reversed(fanout_sets))
        else:
            fanouts = fanout_sets
        for repeat in range(protocol['repeats']):
            for dataset in protocol['datasets']:
                for model in protocol['models']:
                    for values in fanouts:
                        tag='%s-%s-%s-f%s-r%d'%(kind,dataset,model,'-'.join(map(str,values)),repeat)
                        directory=out/tag;directory.mkdir(parents=True,exist_ok=True)
                        baseline=directory/'baseline-trace.json';ours=directory/'ours-trace.json'
                        write_json(baseline,dict(phases=[dict(cores=14,feature_gib=protocol['cache_gib'])]*protocol['epochs']))
                        spec=cache_spec(Path(protocol['data_root'])/(dataset+'.cache'),protocol['cache_gib'])
                        write_json(ours,dict(phases=[dict(cores=14,feature_gib=spec['feature_gib'])]*protocol['epochs']))
                        labels=['base','c1','c1-c2'] if kind=='ablation' else list(METHODS)
                        # In a fanout rerun, qualify MorphGL on the larger fanout first.
                        first = labels.index('morphgl') if fanout_only else 0
                        shift = (first + len(cases)) % len(labels)
                        labels = labels[shift:] + labels[:shift]
                        cases.append(dict(tag=tag,kind=kind,dataset=dataset,model=model,fanouts=list(values),repeat=repeat,
                            cache=spec,baseline_trace=str(baseline),ours_trace=str(ours),labels=labels,
                            root_seed=160001+repeat*1009,policy_seed=2701+repeat*101))
    return cases


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workspace',type=Path,default=WORKSPACE)
    p.add_argument('--datasets',nargs='+',choices=('twitter','uk','ogbn-papers100M'),default=['twitter','uk','ogbn-papers100M'])
    p.add_argument('--models',nargs='+',choices=('gcn','sage','gat'),default=['gcn','sage','gat'])
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--warmup',type=int,default=1)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--cache-gib',type=float,default=8.)
    p.add_argument('--dynamic-mib',type=float,default=256.)
    p.add_argument('--cpu-queue',type=int,default=16,
        help='Uniform SALIENT/MorphGL CPU queue cap; bounded for the high-fanout UK workload')
    p.add_argument('--gpu-buffer-size',type=int,default=10)
    p.add_argument('--job-timeout',type=float,default=3600.)
    p.add_argument('--fanout-only', action='store_true',
        help='Run both fanout settings without the cumulative ablation matrix')
    p.add_argument('--skip-pa-endpoints',action='store_true')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--defer-job', action='append', default=[], metavar='NAME',
        help='Leave this full job pending for a later resume. May be repeated.')
    p.add_argument('--fail-fast',action='store_true')
    args=p.parse_args()
    if not 0<=args.warmup<args.epochs or min(args.repeats,args.cpu_queue,args.gpu_buffer_size)<1:
        p.error('Invalid training, queue or repetition budget')
    if any(not math.isfinite(v) or v<=0 for v in (args.cache_gib,args.dynamic_mib,args.job_timeout)) or args.cache_gib<=2:
        p.error('Positive finite budgets and cache >2 GiB are required')
    if len(set(args.datasets))!=len(args.datasets) or len(set(args.models))!=len(args.models):p.error('Duplicate workload')
    out=args.out.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'campaign.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol_path = out / 'protocol.json'
    prior = json.loads(protocol_path.read_text()) if protocol_path.is_file() else None
    fanout_only = args.fanout_only or bool(prior and prior.get('fanout_only', False))
    fanout_sets = prior['fanout_sets'] if prior else [list(values) for values in FANOUTS]
    signature=dict(workspace=str(args.workspace.resolve()),resources=str(RESOURCES.resolve()),data_root=str(data_root().resolve()),
        datasets=args.datasets,models=args.models,epochs=args.epochs,warmup=args.warmup,repeats=args.repeats,
        cache_gib=args.cache_gib,dynamic_mib=args.dynamic_mib,cpu_queue=args.cpu_queue,gpu_buffer_size=args.gpu_buffer_size,
        pa_endpoints=not args.skip_pa_endpoints,fanout_sets=fanout_sets,ablation_fanouts=[15,10,5])
    if prior is not None:
        protocol = prior
        if (protocol.get('fanout_only', False) != fanout_only
                or any(protocol[k] != value for k, value in signature.items())):
            raise ValueError('Resume protocol differs; use a new output directory')
    else:
        source=out/'source';freeze(source)
        protocol=dict(schema='supplement-cumulative-fanout-v1',**signature,source=str(source),fanout_only=fanout_only,
            original_project=signature['resources'],baselines=[m for m in METHODS if m!='ours'],
            salient_root=str(args.workspace.resolve()/'external/SALIENT_artifact_d89c185'),
            salient_extension_dir=str(resolve_salient(args.workspace.resolve(),RESOURCES.resolve())),
            fanout_order='roots -> hop1 -> hop2 -> hop3; DGL and DUCATI layer lists reversed',
            ablation_contract='All three levels use identical native model computation, C3 off. Base: fixed CPU sampling / GPU-UVA cold supply, no W16/admission. C1: online PPO only. C1+C2: add W16 and future-reference admission.',
            baseline_contract='Author complete MorphGL core and DUCATI allocator, standalone author SALIENT, official cached DGL-UVA. Queue caps are resource-constrained adaptations, not unmodified paper defaults.',
            hotness_contract='Same existing prepared nfeat_counts and adj_counts for all fanout arms; profiling/online adaptation runs normally. No fanout-specific offline re-ranking.',
            timing_contract='Five useful continuous epochs; first excluded only from steady statistics. Initialization, warmup, decision/update and native profiling remain in net; common preparation and process wall time separate.',
            content_scope='Persistent feature values, labels and adjacency, equal upper bound; directory and model/workspace memory measured separately.',
            quality_scope='UK/Twitter synthetic throughput; optional PA common sampled validation endpoint, not convergence or multi-seed confidence.')
        protocol['external_guards']=external_guards(args.workspace.resolve(),protocol['baselines'],
            Path(protocol['salient_root']),Path(protocol['salient_extension_dir']))
        protocol['cases']=make_cases(protocol,out);write_json(out/'protocol.json',protocol)
    validate_runtime_dependencies(protocol)
    snapshot=json.loads((Path(protocol['source'])/'snapshot-manifest.json').read_text())
    for name,digest in {**snapshot['source_sha256'],**snapshot['runtime_asset_sha256']}.items():
        if file_sha(Path(protocol['source'])/name)!=digest:raise ValueError('Frozen source changed: '+name)
    protocol_hash=file_sha(out/'protocol.json')
    planned=[]
    for case in protocol['cases']:
        for label in case['labels']:
            target=out/case['tag']/(label+'.json')
            command=child_command(protocol,case,label,target);validate_command(command)
            planned.append(dict(name='full-'+case['tag']+'-'+label,case=case['tag'],role='full',label=label,
                out=str(target),command=command,**{k:case[k] for k in ('kind','dataset','model','fanouts','repeat')}))
    unknown_deferred = set(args.defer_job) - {job['name'] for job in planned}
    if unknown_deferred:
        p.error('Unknown deferred full jobs: '+', '.join(sorted(unknown_deferred)))
    write_json(out/'commands.json',dict(protocol_sha256=protocol_hash,full_jobs=planned))
    print(json.dumps(dict(campaign=str(out),formal_jobs=len(planned),ablation_jobs=sum(j['kind']=='ablation' for j in planned),
        fanout_jobs=sum(j['kind']=='fanout' for j in planned),epochs=args.epochs,warmup=args.warmup,execute=args.execute)),flush=True)
    if not args.execute:return
    state=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else dict(jobs=[])
    record_interrupted_attempts(state)
    completed = {job['name'] for job in state['jobs'] if job['status'] == 'complete'}
    deferred = set(args.defer_job) - completed
    state['deferred_jobs'] = sorted(deferred)
    state.pop('ended',None)
    state.pop('failed_jobs',None)
    state.update(status='running',pid=os.getpid(),protocol_sha256=protocol_hash,expected_formal_jobs=len(planned),started=state.get('started',time.time()))
    environments={official:environment(Path(protocol['workspace']),official,Path(protocol['resources']),protocol['data_root'])
                  for official in (False,True)}
    for env in environments.values():
        env.update(THESISGNN_WORKSPACE_ROOT=protocol['workspace'],THESISGNN_RESOURCE_ROOT=protocol['resources'],
            OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    def persist():
        state['heartbeat']=time.time();state['completed_formal_jobs']=sum(j['role']=='full' and j['status']=='complete' for j in state['jobs'])
        write_json(out/'status.json',state)
    def guard():
        if file_sha(out/'protocol.json')!=protocol_hash:raise ValueError('Protocol changed during campaign')
        for name,digest in protocol['external_guards'].items():
            if file_sha(name)!=digest:raise ValueError('External author source/binary changed: '+name)
    def run(item,official=False):
        guard();validate_command(item['command'])
        existing=next((j for j in state['jobs'] if j['name']==item['name']),None)
        if existing and existing['status']=='complete':
            if file_sha(Path(existing['out']))!=existing['sha256']:raise ValueError('Completed result changed: '+item['name'])
            return existing
        if existing and not args.retry_failed:return existing
        target=Path(item['out']);command=list(map(str,item['command']))
        job=existing or dict(name=item['name'])
        if existing:
            attempts=job.setdefault('attempts',[]);attempts.append({k:v for k,v in job.items() if k!='attempts'})
            target=target.with_name(target.stem+'-attempt'+str(len(attempts)+1)+target.suffix)
            command[command.index('--out')+1]=str(target)
            job.clear()
            job.update(name=item['name'],attempts=attempts)
        else:state['jobs'].append(job)
        if target.exists():raise FileExistsError(target)
        target.parent.mkdir(parents=True,exist_ok=True)
        job.update({k:v for k,v in item.items() if k not in ('out','command')})
        job.update(status='running',out=str(target),command=command,started=time.time());job.pop('error',None);persist()
        print(json.dumps(dict(name=job['name'],status='running',completed=state['completed_formal_jobs'],total=len(planned))),flush=True)
        child=None
        try:
            with target.with_suffix('.driver.log').open('x') as log:
                child=subprocess.Popen(command,cwd=protocol['source'],env=environments[official],
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                job['pid']=child.pid;persist();deadline=time.monotonic()+args.job_timeout;last_note=time.monotonic()
                while True:
                    try:code=child.wait(timeout=min(10.,max(.01,deadline-time.monotonic())));break
                    except subprocess.TimeoutExpired:
                        persist()
                        if time.monotonic()>=deadline:raise TimeoutError('Child exceeded the declared wall-time limit')
                        if time.monotonic()-last_note>=60:
                            print(json.dumps(dict(name=job['name'],status='running',elapsed=time.time()-job['started'])),flush=True)
                            last_note=time.monotonic()
            job['exit_code']=code
            if code:raise RuntimeError('Child exit '+str(code)+'; inspect '+str(target.with_suffix('.driver.log')))
            raw=json.loads(target.read_text())
            if raw['status'] not in ('complete','passed'):raise ValueError('Child returned an incomplete result')
            if item['role'] == 'full':
                for key in ('dataset', 'model', 'fanouts'):
                    if raw['config'].get(key) != item[key]:
                        raise ValueError(f'Result differs from the planned {key}: {target}')
            if item['role'] in ('full','smoke'):
                job['metrics']=metrics(raw,args.warmup if item['role']=='full' else 1)
            guard();job.update(status='complete',sha256=file_sha(target))
        except BaseException as error:
            job.update(status='failed',error=repr(error))
            if child is not None:
                try:
                    stop_child(child)
                except (RuntimeError, OSError) as cleanup_error:
                    job['cleanup_error'] = str(cleanup_error)
                    raise RuntimeError(f"Cannot proceed while child {child.pid} is still active") from error
                job['exit_code'] = child.returncode
            if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
            if args.fail_fast:raise
        finally:job['ended']=time.time();persist()
        print(json.dumps(dict(name=job['name'],status=job['status'],seconds=job['ended']-job['started'],
            steady_seconds=job.get('metrics',{}).get('mean_epoch_seconds'))),flush=True)
        return job
    persist()
    try:
        source=Path(protocol['source']);python=Path(protocol['workspace'])/'envs/morph/bin/python'
        for mode in ('custom','official'):
            py=Path(protocol['workspace'])/'envs'/('official' if mode=='official' else 'morph')/'bin/python'
            target=out/('qualification-fanout-'+mode+'.json')
            command=list(map(str,[py,'-B',source/'checks/supplement_fanout.py','--mode',mode,'--workspace',protocol['workspace'],
                '--salient-extension-dir',protocol['salient_extension_dir'],'--out',target]))
            job=run(dict(name='qualification-fanout-'+mode,role='qualification',out=str(target),command=command),mode=='official')
            if job['status']!='complete':raise RuntimeError('Sampler ordering qualification failed')
        if not protocol.get('fanout_only', False):
            # Test each chapter combination at real 1024-root batch size.
            dataset = protocol['datasets'][0]
            smoke_template = next(case for case in protocol['cases'] if case['dataset'] == dataset)
            small, large = protocol['fanout_sets']
            variants = [(profile, small) for profile in ('base', 'c1', 'c1-c2', 'full')]
            variants.append(('full', large))
            for model in protocol['models']:
                for profile, fanouts in variants:
                    name = 'smoke-%s-%s-%s-f%s' % (dataset, model, profile, '-'.join(map(str, fanouts)))
                    case = dict(smoke_template, kind='ablation', model=model, fanouts=fanouts)
                    trace = out/'smoke'/('trace-'+name+'.json')
                    trace.parent.mkdir(exist_ok=True)
                    write_json(trace, dict(phases=[dict(cores=14, feature_gib=case['cache']['feature_gib'])]*2))
                    case['ours_trace'] = str(trace)
                    target = out/'smoke'/(name+'.json')
                    job = run(dict(name=name, role='smoke', out=str(target),
                        command=child_command(protocol, case, profile, target, max_batches=32)))
                    if job['status'] != 'complete':
                        raise RuntimeError('Chapter/runtime smoke failed: '+name)
        for case in protocol['cases']:
            current=[]
            for item in (j for j in planned if j['case']==case['tag']):
                if item['name'] in deferred:
                    print(json.dumps(dict(name=item['name'],status='deferred')),flush=True)
                    continue
                job=run(item,item['label'] in ('salient','dgl-uva') and case['kind']=='fanout');current.append(job)
            if len(current) == len(case['labels']) and all(j['status']=='complete' for j in current):
                raw=[json.loads(Path(j['out']).read_text()) for j in current]
                for right in raw[1:]:verify_pair(raw[0],right)
                if case['dataset']=='ogbn-papers100M' and protocol['pa_endpoints']:
                    inputs=out/case['tag']/'quality-inputs.json'
                    write_json(inputs,dict(checkpoints=[dict(label=j['label'],path=j['metrics']['checkpoint'],sha256=j['metrics']['checkpoint_sha256']) for j in current]))
                    target=out/case['tag']/'quality.json'
                    run(dict(name='quality-'+case['tag'],role='quality',case=case['tag'],out=str(target),
                        command=list(map(str,[python,'-B',source/'experiments/evaluate_joint.py','--inputs',inputs,'--model',case['model'],'--out',target]))))
                del raw
            from experiments.summarize_supplement import summarize
            summarize(protocol,state,out,verify_raw=False)
        failed=[j['name'] for j in state['jobs'] if j['status']!='complete']
        state.update(status='complete' if not failed and state['completed_formal_jobs']==len(planned) else 'partial',
            failed_jobs=failed,ended=time.time());persist()
        from experiments.summarize_supplement import summarize
        summarize(protocol,state,out,verify_raw=True)
        if set(failed) - deferred:
            raise RuntimeError('Campaign has failed jobs; use --retry-failed')
        print(json.dumps(dict(status=state['status'], completed_formal_jobs=state['completed_formal_jobs'],
            deferred_jobs=state['deferred_jobs'])),flush=True)
    except BaseException:
        if state.get('status')!='partial':state['status']='interrupted' if sys.exc_info()[0] is KeyboardInterrupt else 'failed'
        state['error']=traceback.format_exc();persist();raise


if __name__=='__main__':main()
