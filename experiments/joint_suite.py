"""Freeze and serially run the joint chapters against five baseline families.

Without --execute, freeze a source/command plan only. No historical performance
denominator is reused. --retry-failed preserves failures in new attempt files.
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.joint_protocol import BASELINES,DATASETS,MODELS,cache_spec,file_sha,write_json,result_metrics,verify_work,validate_command
from thesisgnn.paths import data_root,lock_state,WORKSPACE,RESOURCES
from thesisgnn.utils.common import source_hashes


def freeze(target):
    hashes=source_hashes()
    target.mkdir()
    for name,digest in hashes.items():
        destination=target/name;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,destination)
        assert file_sha(destination)==digest
    assets={}
    for original in (ROOT/'third_party').rglob('*'):
        if not original.is_file() or '__pycache__' in original.parts:continue
        name=str(original.relative_to(ROOT))
        destination=target/name;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(original,destination);assets[name]=file_sha(destination)
    write_json(target/'snapshot-manifest.json',dict(original_root=str(ROOT),
        source_sha256=hashes,runtime_asset_sha256=assets))


def environment(workspace,official,original_project,prepared_root=None):
    env=os.environ.copy()
    for key in ('DGL_FFI','DGL_LIBRARY_PATH','PYTHONPATH'):
        env.pop(key,None)
    cuda=workspace/'external/cuda-11.8-complete'
    label='official' if official else 'morph'
    env.update(THESISGNN_DATA_ROOT=str(prepared_root or data_root().resolve()),
        THESISGNN_WEIGHTS_ROOT=str((original_project/'checkpoints/initial').resolve()),
        THESISGNN_BUILD_ROOT=str((original_project/'.cache/build').resolve()),
        THESISGNN_LOCK_DIR=str(lock_state().resolve()),
        CUDA_HOME=str(cuda),PYTHONUNBUFFERED='1',MAX_JOBS=env.get('MAX_JOBS','4'),
        LD_LIBRARY_PATH=str(workspace/'envs'/label/'lib')+':'+str(cuda/'lib64'))
    return env


def command(protocol,case,method,out,smoke=False):
    source=Path(protocol['source']);workspace=Path(protocol['workspace'])
    python=workspace/'envs'/('morph' if method in ('ours','morphgl','ducati') else 'official')/'bin/python'
    trace=case['ours_smoke_trace' if smoke else 'ours_trace'] if method=='ours' else case['baseline_trace']
    common=['--dataset',case['dataset'],'--model',case['model'],'--trace',trace,
        '--out',str(out),'--root-seed',str(case['root_seed'])]
    if smoke:common+=['--max-batches','64']
    if method=='ours':
        return [str(python),'-B',str(source/'adaptive.py'),*common,'--joint-chapters',
            '--execution-space','shared','--controllers','ppo-resource',
            '--lookahead','16','--score-discard','16','--training-gaps',
            '--policy-seed',str(case['policy_seed']),'--feature-ceiling-gib',str(case['cache']['feature_gib']),
            '--dynamic-mib',str(protocol['dynamic_mib'])]
    if method in ('morphgl','ducati'):
        result=[str(python),'-B',str(source/'experiments/joint_native_baseline.py'),
            *common,'--method',method,'--workspace-root',str(workspace),'--cache-gib',str(protocol['cache_gib']),
            '--cpu-queue',str(protocol['native_cpu_queue'])]
        if protocol.get('native_gpu_buffer_size') is not None:
            result+=['--gpu-buffer-size',str(protocol['native_gpu_buffer_size'])]
        return result
    result=[str(python),'-B',str(source/'experiments/external_trace.py'),*common,
        '--method',{'salient':'salient-native','pyg':'pyg','dgl-uva':'dgl-uva','dgl-uva-nocache':'dgl-uva'}[method],
        '--workspace-root',str(workspace),'--feature-ceiling-gib',str(protocol['cache_gib'])]
    if method=='pyg':result+=['--pyg-sampler','pyg-lib','--pyg-workers','phase']
    if method=='dgl-uva-nocache':result+=['--fixed-cache-gib','0']
    if method=='salient':result+=['--salient-root',protocol['salient_root'],
        '--salient-extension-dir',protocol['salient_extension_dir'],'--salient-queue','48']
    return result


def auxiliary_commands(protocol,out):
    """Use the same preflighted commands for qualification, quality and summary."""
    out=Path(out);source=Path(protocol['source'])
    python=Path(protocol['workspace'])/'envs/morph/bin/python'
    target=out/'joint-cuda-qualification.json'
    jobs=[dict(name='joint-cuda-qualification',role='qualification',out=str(target),
        command=list(map(str,[python,'-B',source/'checks/joint_pipeline.py','--out',target])))]
    for case in protocol['cases']:
        directory=out/case['tag'];target=directory/'ours-smoke.json'
        jobs.append(dict(name='smoke-'+case['tag'],role='smoke',out=str(target),
            command=command(protocol,case,'ours',target,True)))
        if case['dataset']=='ogbn-papers100M' and protocol['quality']:
            target=directory/'quality.json'
            jobs.append(dict(name='quality-'+case['tag'],role='quality',out=str(target),
                command=list(map(str,[python,'-B',source/'experiments/evaluate_joint.py',
                    '--inputs',directory/'quality-inputs.json','--model',case['model'],'--out',target]))))
    jobs.append(dict(name='main-summary',role='summary',
        command=list(map(str,[python,'-B',source/'experiments/summarize_joint.py','--campaign',out]))))
    return jobs


def write_command_plan(out,plan):
    """Keep the original generated plan when repairing orchestration only."""
    path=Path(out)/'commands.json'
    archived=None
    if path.exists() and json.loads(path.read_text())!=plan:
        digest=file_sha(path)
        archived=Path(out)/'command-plans'/('commands-'+digest+'.json')
        archived.parent.mkdir(parents=True,exist_ok=True)
        if archived.exists():assert file_sha(archived)==digest
        else:shutil.copy2(path,archived)
    write_json(path,plan)
    return archived


def validate_runtime_dependencies(protocol):
    workspace=Path(protocol['workspace']);project=Path(protocol['original_project'])
    required=[workspace/'envs/morph/bin/python',workspace/'envs/official/bin/python',
        workspace/'external/cuda-11.8-complete/bin/nvcc',
        project/'.cache/build/dgl-cython-ffi/build-manifest.json']
    if 'salient' in protocol['baselines']:
        required += [Path(protocol['salient_root'])/'fast_trainer/train.py',
            Path(protocol['salient_extension_dir'])/'fast_sampler.so']
    if any(m in protocol['baselines'] for m in ('morphgl','ducati')):
        required += [workspace/'baselines/MorphGL/MorphGL/profiler.py',
            workspace/'baselines/MorphGL/third_party/ducati/DualCacheAllocator.py',
            workspace/'src/readonly_graph.py']
    if 'pyg' in protocol['baselines']:
        required += [workspace/'external/pyg-lib-0.4.0-pt20cu118/extracted',
            workspace/'baselines/pyglib_block_adapter.py']
    missing=[str(p) for p in required if not p.exists()]
    if missing:raise FileNotFoundError('Missing runtime dependencies: '+', '.join(missing))


def external_guards(workspace,baselines,salient_root,salient_extension):
    files=set()
    if any(m in baselines for m in ('morphgl','ducati')):
        native=workspace/'baselines/MorphGL'
        files.update([native/'loaders.py',workspace/'src/readonly_graph.py'])
        for part in ('MorphGL','third_party/ducati','third_party/salient/fast_trainer','third_party/salient/fast_sampler'):
            files.update(p for p in (native/part).rglob('*') if p.is_file()
                and p.suffix in ('.py','.cpp','.cu','.h','.hpp')
                and not {'.ipynb_checkpoints','__pycache__','build'}.intersection(p.parts))
        files.update((workspace/'envs/morph/lib/python3.9/site-packages').glob('fast_sampler*.so'))
    if 'salient' in baselines:
        files.update(p for p in (salient_root/'fast_trainer').glob('*.py') if p.is_file())
        files.add(salient_extension/'fast_sampler.so')
    if 'pyg' in baselines:files.add(workspace/'baselines/pyglib_block_adapter.py')
    return {str(p.resolve()):file_sha(p) for p in sorted(files)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workspace',type=Path,default=WORKSPACE)
    parser.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    parser.add_argument('--baselines',nargs='+',choices=BASELINES,default=list(BASELINES))
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--warmup',type=int,default=1)
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--cache-gib',type=float,default=15.)
    parser.add_argument('--dynamic-mib',type=float,default=256.)
    parser.add_argument('--native-cpu-queue',type=int,default=48)
    parser.add_argument('--native-gpu-buffer-size',type=int,default=None,
        help='Set 10 for the released author buffer configuration; omitted preserves legacy campaign commands')
    parser.add_argument('--job-timeout',type=float,default=3600.,help='Seconds per child including preparation')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--retry-failed',action='store_true')
    parser.add_argument('--skip-quality',action='store_true')
    args=parser.parse_args()
    if not 0<=args.warmup<args.epochs or args.repeats<1 or args.epochs<2:
        parser.error('Need positive repeats and at least one measured epoch')
    if not all(math.isfinite(v) for v in (args.cache_gib,args.dynamic_mib,args.job_timeout)) or args.cache_gib<=2 or args.dynamic_mib<=0 or args.native_cpu_queue<1 or args.job_timeout<=0:
        parser.error('Invalid cache/reservation/queue/deadline')
    for values in (args.datasets,args.models,args.baselines):
        if len(set(values))!=len(values):parser.error('Duplicate workload or baseline')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    signature=dict(workspace=str(args.workspace.resolve()),original_project=str(RESOURCES.resolve()),
        data_root=str(data_root().resolve()),
        datasets=args.datasets,models=args.models,baselines=args.baselines,epochs=args.epochs,
        warmup_epochs=args.warmup,repeats=args.repeats,cache_gib=args.cache_gib,
        dynamic_mib=args.dynamic_mib,native_cpu_queue=args.native_cpu_queue,quality=not args.skip_quality)
    if args.native_gpu_buffer_size is not None:
        if args.native_gpu_buffer_size<1:parser.error('GPU buffer must be positive')
        signature['native_gpu_buffer_size']=args.native_gpu_buffer_size
    campaign_lock=(out/'campaign.lock').open('a+')
    fcntl.flock(campaign_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'protocol.json').exists():
        protocol=json.loads((out/'protocol.json').read_text())
        assert all(protocol[k]==v for k,v in signature.items()),'Resume protocol differs'
    else:
        source=out/'source';freeze(source)
        protocol=dict(schema='joint-three-chapters-comparison-v1',**signature,
            source=str(source),salient_root=str(args.workspace.resolve()/'external/SALIENT_artifact_d89c185'),
            salient_extension_dir=str(args.workspace.resolve()/'external/SALIENT_artifact_d89c185/native-build/lib'),
            cases=[],timing='Continuous useful training; warmup excluded only from steady means, retained in net; no reset.',
            resources='Fixed14 helper CPUs; equal persistent cached-content upper budget, system-specific split; metadata/workspace extra.',
            root_order='Common root permutations; native mixed/SALIENT may reorder; equal Adam count required.',
            quality_scope='PA endpoint full125265 sampled validation; not convergence. UK/TW synthetic throughput.')
        protocol['external_guards']=external_guards(args.workspace.resolve(),args.baselines,
            Path(protocol['salient_root']),Path(protocol['salient_extension_dir']))
        for repeat in range(args.repeats):
            for dataset in args.datasets:
                spec=cache_spec(data_root()/(dataset+'.cache'),args.cache_gib)
                for model in args.models:
                    tag=dataset+'-'+model+'-r'+str(repeat)
                    directory=out/tag;directory.mkdir(exist_ok=True)
                    baseline_trace=directory/'baseline-trace.json'
                    ours_trace=directory/'ours-trace.json'
                    smoke_trace=directory/'ours-smoke-trace.json'
                    write_json(baseline_trace,dict(phases=[dict(cores=14,feature_gib=args.cache_gib)]*args.epochs))
                    write_json(ours_trace,dict(phases=[dict(cores=14,feature_gib=spec['feature_gib'])]*args.epochs))
                    write_json(smoke_trace,dict(phases=[dict(cores=14,feature_gib=spec['feature_gib'])]*2))
                    protocol['cases'].append(dict(tag=tag,dataset=dataset,model=model,repeat=repeat,
                        root_seed=160001+repeat*1009,policy_seed=2701+repeat*101,cache=spec,
                        baseline_trace=str(baseline_trace),ours_trace=str(ours_trace),ours_smoke_trace=str(smoke_trace)))
        write_json(out/'protocol.json',protocol)
    validate_runtime_dependencies(protocol)
    for name,digest in protocol['external_guards'].items():
        assert file_sha(name)==digest,'External baseline changed: '+name
    manifest=json.loads((Path(protocol['source'])/'snapshot-manifest.json').read_text())
    for name,value in {**manifest['source_sha256'],**manifest['runtime_asset_sha256']}.items():
        assert file_sha(Path(protocol['source'])/name)==value,'Frozen source changed: '+name
    protocol_digest=file_sha(out/'protocol.json')
    planned=[]
    for index,case in enumerate(protocol['cases']):
        methods=['ours',*protocol['baselines']]
        offset=index%len(methods);methods=methods[offset:]+methods[:offset]
        for method in methods:
            target=out/case['tag']/(method+'.json')
            generated=command(protocol,case,method,target)
            validate_command(generated)
            planned.append(dict(case=case['tag'],method=method,out=str(target),
                command=generated))
    auxiliary=auxiliary_commands(protocol,out)
    for item in auxiliary:validate_command(item['command'])
    auxiliary_by_name={item['name']:item for item in auxiliary}
    write_command_plan(out,dict(protocol_sha256=protocol_digest,full_jobs=planned,auxiliary_jobs=auxiliary,
        toy_qualification=True,real_graph_candidate_smoke_jobs=len(protocol['cases']),
        command_validation='All full, qualification, smoke, PA quality and summary arguments parsed; no GPU imports',
        coordinator_sha256=file_sha(ROOT/'experiments/joint_suite.py'),
        coordinator_helper_sha256=file_sha(ROOT/'experiments/joint_protocol.py')))
    print(json.dumps(dict(campaign=str(out),cases=len(protocol['cases']),full_jobs=len(planned),
        epochs_per_job=args.epochs,measured_epochs=args.epochs-args.warmup,execute=args.execute,
        report=str(out/'summary/REPORT.md'))),flush=True)
    if not args.execute:return
    coordinator=lock_state();coordinator.mkdir(parents=True,exist_ok=True)
    global_driver=(coordinator/'joint-suite-driver.lock').open('a+')
    fcntl.flock(global_driver,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else dict(status='running',jobs=[])
    if 'error' in state:
        state.setdefault('previous_failures',[]).append(dict(pid=state.get('pid'),error=state.pop('error')))
    state.update(status='running',pid=os.getpid(),protocol_sha256=protocol_digest)
    write_json(out/'status.json',state)
    workspace=Path(protocol['workspace'])
    custom_env=environment(workspace,False,Path(protocol['original_project']),protocol['data_root'])
    official_env=environment(workspace,True,Path(protocol['original_project']),protocol['data_root'])
    def run(name,role,target,cmd,official=False,**extra):
        cmd=list(map(str,cmd))
        # Validate before creating a job record, so preflight errors cannot
        # leave a name-only entry that breaks a later resume.
        validate_command(cmd)
        assert file_sha(out/'protocol.json')==protocol_digest
        for path,digest in protocol['external_guards'].items():
            assert file_sha(path)==digest,'External baseline changed: '+path
        existing=next((j for j in state['jobs'] if j['name']==name),None)
        if existing is not None and existing.get('status')=='complete':
            raw=json.loads(Path(existing['out']).read_text())
            assert raw['status'] in ('complete','passed') and file_sha(Path(existing['out']))==existing['sha256']
            return existing
        job=existing
        if existing is not None:
            if not args.retry_failed:raise RuntimeError('Keep failure; use --retry-failed for a new attempt: '+name)
            attempts=existing.setdefault('attempts',[])
            attempts.append({k:v for k,v in existing.items() if k!='attempts'})
            target=target.with_name(target.stem+'-attempt'+str(len(attempts)+1)+target.suffix)
            # Replace the original --out argument, not unrelated checkpoint paths.
            cmd=list(map(str,cmd));cmd[cmd.index('--out')+1]=str(target)
        else:
            job=dict(name=name);state['jobs'].append(job)
        job.pop('error',None)
        assert not target.exists(),'Refusing to overwrite '+str(target)
        job.update(role=role,out=str(target),command=list(map(str,cmd)),status='running',started=time.time(),**extra)
        write_json(out/'status.json',state)
        with target.with_suffix('.driver.log').open('x') as log:
            child=subprocess.Popen(job['command'],cwd=protocol['source'],
                env=official_env if official else custom_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            job['pid']=child.pid;write_json(out/'status.json',state)
            try:
                code=child.wait(timeout=args.job_timeout)
            except BaseException:
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=20)
                job.update(status='failed',ended=time.time(),error='interrupted or deadline exceeded')
                write_json(out/'status.json',state)
                raise
        job.update(exit_code=code,ended=time.time())
        if code:
            job['status']='failed';write_json(out/'status.json',state)
            raise RuntimeError(name+' failed; preserve '+str(target.with_suffix('.driver.log')))
        raw=json.loads(target.read_text())
        for path,digest in protocol['external_guards'].items():
            assert file_sha(path)==digest,'External baseline changed during job: '+path
        if raw['status'] not in ('complete','passed'):raise RuntimeError('Child incomplete: '+name)
        if role=='full':
            result_metrics(raw,args.warmup,candidate=extra['method']=='ours')
            if extra['method']=='ours':assert raw.get('joint_chapters') and raw['config']['joint_chapters']
        job.update(status='complete',sha256=file_sha(target))
        write_json(out/'status.json',state)
        print(json.dumps(dict(name=name,status='complete',seconds=job['ended']-job['started'])),flush=True)
        return job
    try:
        source=Path(protocol['source'])
        item=auxiliary_by_name['joint-cuda-qualification']
        run(item['name'],item['role'],Path(item['out']),item['command'])
        for index,case in enumerate(protocol['cases']):
            item=auxiliary_by_name['smoke-'+case['tag']]
            run(item['name'],item['role'],Path(item['out']),item['command'])
            for item in [p for p in planned if p['case']==case['tag']]:
                run('full-'+case['tag']+'-'+item['method'],'full',Path(item['out']),item['command'],
                    official=item['method'] not in ('ours','morphgl','ducati'),
                    dataset=case['dataset'],model=case['model'],repeat=case['repeat'],method=item['method'])
            jobs=[j for j in state['jobs'] if j.get('role')=='full' and
                (j['dataset'],j['model'],j['repeat'])==(case['dataset'],case['model'],case['repeat'])]
            raw_ours=json.loads(Path(next(j for j in jobs if j['method']=='ours')['out']).read_text())
            for job in jobs:
                if job['method']!='ours':verify_work(raw_ours,json.loads(Path(job['out']).read_text()))
            if case['dataset']=='ogbn-papers100M' and protocol['quality']:
                entries=[]
                for job in jobs:
                    raw=json.loads(Path(job['out']).read_text())
                    metrics=result_metrics(raw,args.warmup,candidate=job['method']=='ours')
                    entries.append(dict(label=job['method'],path=metrics['checkpoint'],sha256=metrics['checkpoint_sha256']))
                inputs=out/case['tag']/'quality-inputs.json'
                write_json(inputs,dict(checkpoints=entries))
                item=auxiliary_by_name['quality-'+case['tag']]
                run(item['name'],item['role'],Path(item['out']),item['command'],
                    model=case['model'],repeat=case['repeat'])
        subprocess.run(auxiliary_by_name['main-summary']['command'],cwd=source,env=custom_env,check=True)
        state.update(status='complete',summary=str(out/'summary/REPORT.md'))
        write_json(out/'status.json',state)
    except BaseException:
        state.update(status='failed',error=traceback.format_exc())
        write_json(out/'status.json',state)
        raise


if __name__=='__main__':main()
