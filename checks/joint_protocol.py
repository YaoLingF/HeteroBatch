"""CPU-only checks of work pairing, warmup accounting and generated commands."""
import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.joint_protocol import result_metrics,verify_work,write_json,cache_spec,BASELINES,validate_command,file_sha
from experiments.joint_suite import command,auxiliary_commands,write_command_plan
from experiments.summarize_joint import build_summary


def rejected(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Invalid pairing was accepted')


def check_resume(candidate,baseline):
    """Replay the 49-complete/name-only failure using CPU fixtures and fake children."""
    from contextlib import redirect_stdout
    import io
    import shutil
    from unittest.mock import patch
    import experiments.joint_suite as suite

    candidate=copy.deepcopy(candidate)
    candidate['joint_chapters']=dict(fixture=True)
    with tempfile.TemporaryDirectory(prefix='joint-resume-fixture-') as directory:
        folder=Path(directory);out=folder/'campaign';out.mkdir()
        source=out/'source';source.mkdir();source_hashes={}
        for name in ('adaptive.py','thesisgnn/cli/adaptive.py','checks/joint_pipeline.py',
            'experiments/joint_native_baseline.py','experiments/external_trace.py',
            'experiments/evaluate_joint.py','experiments/summarize_joint.py'):
            target=source/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/name,target);source_hashes[name]=file_sha(target)
        write_json(source/'snapshot-manifest.json',dict(source_sha256=source_hashes,runtime_asset_sha256={}))
        workspace=folder/'workspace';prepared=folder/'prepared'
        protocol=dict(workspace=str(workspace.resolve()),
            original_project=str(getattr(suite,'RESOURCES',ROOT).resolve()),data_root=str(prepared.resolve()),
            datasets=['uk','twitter','ogbn-papers100M'],models=['sage','gcn','gat'],baselines=list(BASELINES),
            epochs=5,warmup_epochs=1,repeats=1,cache_gib=15.,dynamic_mib=256.,native_cpu_queue=48,quality=True,
            source=str(source),external_guards={},salient_root='/fixture/salient',
            salient_extension_dir='/fixture/salient-build',cases=[])
        for dataset in protocol['datasets']:
            for model in protocol['models']:
                tag=dataset+'-'+model+'-r0';(out/tag).mkdir()
                case=dict(tag=tag,dataset=dataset,model=model,repeat=0,root_seed=123,policy_seed=42,
                    cache=dict(feature_gib=12.))
                for key in ('baseline_trace','ours_trace','ours_smoke_trace'):
                    path=out/tag/(key+'.json');write_json(path,dict(phases=[]));case[key]=str(path)
                protocol['cases'].append(case)
        write_json(out/'protocol.json',protocol)
        state=dict(status='failed',error='Legacy Path parsing failure',jobs=[])
        protected={str(source/name):digest for name,digest in source_hashes.items()}
        def completed(name,role,target,raw,**metadata):
            write_json(target,raw);digest=file_sha(target);protected[str(target)]=digest
            state['jobs'].append(dict(name=name,role=role,status='complete',out=str(target),sha256=digest,**metadata))
        completed('joint-cuda-qualification','qualification',out/'joint-cuda-qualification.json',dict(status='passed'))
        for case in protocol['cases'][:7]:
            completed('smoke-'+case['tag'],'smoke',out/case['tag']/'ours-smoke.json',dict(status='passed'))
            for method in ('ours',*BASELINES):
                # Also cover a successful result whose original attempt failed.
                filename=method+'-attempt2.json' if (case['tag'],method)==('uk-sage-r0','morphgl') else method+'.json'
                completed('full-'+case['tag']+'-'+method,'full',out/case['tag']/filename,
                    copy.deepcopy(candidate if method=='ours' else baseline),dataset=case['dataset'],
                    model=case['model'],repeat=0,method=method)
        legacy_name='quality-ogbn-papers100M-sage-r0'
        state['jobs'].append(dict(name=legacy_name));write_json(out/'status.json',state)
        original_outs={j['name']:j['out'] for j in state['jobs'] if j.get('status')=='complete'}
        launched=[];summaries=[]
        class FakeChild:
            def __init__(self,cmd,**kwargs):
                assert all(isinstance(x,str) for x in cmd)
                target=Path(cmd[cmd.index('--out')+1]);assert not target.exists()
                entry=Path(cmd[2]).name
                if entry=='evaluate_joint.py':
                    raw=dict(status='complete',rows=[dict(label=m,accuracy=.5) for m in ('ours',*BASELINES)])
                elif target.stem=='ours-smoke':raw=dict(status='passed')
                else:raw=copy.deepcopy(candidate if entry=='adaptive.py' else baseline)
                write_json(target,raw);launched.append(dict(entry=entry,out=str(target)))
                self.pid=900000+len(launched)
            def wait(self,timeout=None):return 0
        def summarize(cmd,**kwargs):
            assert all(isinstance(x,str) for x in cmd)
            assert Path(cmd[2]).name=='summarize_joint.py'
            summary=build_summary(protocol,json.loads((out/'status.json').read_text()))
            assert len(summary['runs'])==63 and len(summary['quality'])==21
            summaries.append(summary)
        argv=['joint_suite.py','--out',str(out),'--workspace',str(workspace),'--execute','--retry-failed']
        with patch.object(sys,'argv',argv),patch.object(suite,'data_root',return_value=prepared),\
            patch.object(suite,'lock_state',return_value=folder/'locks'),\
            patch.object(suite,'validate_runtime_dependencies'),\
            patch.object(suite.subprocess,'Popen',FakeChild),patch.object(suite.subprocess,'run',summarize),\
            redirect_stdout(io.StringIO()):
            suite.main()
        resumed=json.loads((out/'status.json').read_text())
        assert resumed['status']=='complete' and len(summaries)==1
        assert len(launched)==19  # 14 full jobs, two smoke jobs and three PA evaluations.
        assert sum(j['role']=='full' for j in resumed['jobs'])==63
        assert sum(j['role']=='quality' for j in resumed['jobs'])==3
        assert all(file_sha(path)==digest for path,digest in protected.items())
        assert all(next(j for j in resumed['jobs'] if j['name']==name)['out']==path for name,path in original_outs.items())
        recovered=next(j for j in resumed['jobs'] if j['name']==legacy_name)
        assert recovered['status']=='complete' and recovered['attempts']==[dict(name=legacy_name)]
        assert Path(recovered['out']).name=='quality-attempt2.json'
        plan=json.loads((out/'commands.json').read_text())
        assert len(plan['full_jobs'])==63 and len(plan['auxiliary_jobs'])==14
    return dict(completed_full_jobs_reused=49,new_full_jobs=14,new_smoke_jobs=2,
        pa_evaluations=3,name_only_job_recovered=True,frozen_sources_unchanged=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    import numpy as np
    from thesisgnn.supply.joint import partition_layout
    for n in (0,1,3,4,5,100,1048576):
        for width in (8,128,256):
            static,dynamic=partition_layout(n,width)
            assert static>=0 and dynamic>=0 and dynamic%4==0 and static+dynamic==n
    rejected(lambda:partition_layout(-1,128))
    rejected(lambda:partition_layout(100,0))
    rejected(lambda:partition_layout(100,128,float('nan')))
    epochs=[dict(epoch=i,seconds=20. if i==0 else 2.,nodes=2048,batches=2,
        roots_sha256=str(i),adam_steps=[2*(i+1)],cores=14,
        gpu_peak_allocated=123,gpu_peak_reserved=456,resource_samples=[]) for i in range(5)]
    candidate=dict(status='complete',source_changed_during_run=False,
        config=dict(joint_chapters=True),weights_sha256='canonical',dataset_identity={'x':'same'},
        preparation_seconds=10.,arms=[dict(status='complete',controller='ppo-resource',
        epochs=epochs,net_seconds=35.,final_checkpoint='toy.pt',final_checkpoint_sha256='toy')])
    baseline=dict(status='complete',source_changed_during_run=False,weights_sha256='canonical',
        dataset_identity={'x':'same'},preparation_seconds=10.,epochs=copy.deepcopy(epochs),
        net_seconds=35.,final_checkpoint='baseline.pt',final_checkpoint_sha256='toy')
    metrics=result_metrics(candidate,1,True)
    assert metrics['mean_epoch_seconds']==2. and metrics['net_seconds']==35.
    assert metrics['preparation_plus_net_seconds']==45. and metrics['measured_epochs']==4
    assert verify_work(candidate,baseline)['equal_roots_and_steps']
    for key in ('nodes','batches','roots_sha256','adam_steps','cores'):
        changed=copy.deepcopy(baseline)
        changed['epochs'][1][key]='different'
        rejected(lambda:verify_work(candidate,changed))
    changed=copy.deepcopy(baseline);changed['weights_sha256']='other'
    rejected(lambda:verify_work(candidate,changed))
    changed=copy.deepcopy(candidate);changed['config']['joint_chapters']=False
    rejected(lambda:result_metrics(changed,1,True))
    changed=copy.deepcopy(candidate);changed['config']['max_batches']=32
    rejected(lambda:verify_work(changed,baseline))
    changed=copy.deepcopy(baseline);changed['qualification_only']=True
    rejected(lambda:verify_work(candidate,changed))
    with tempfile.TemporaryDirectory(prefix='joint-cpu-fixture-') as folder:
        folder=Path(folder)
        np.save(folder/'x.npy',np.zeros((64,8),dtype=np.float16))
        np.save(folder/'y.npy',np.zeros(64,dtype=np.int64))
        np.save(folder/'rowptr.npy',np.arange(65,dtype=np.int64))
        spec=cache_spec(folder,2048/2**30,128/2**30)
        assert spec['feature_rows']<=64
        assert spec['feature_rows']*16+spec['label_bytes']+spec['adjacency_bytes']<=2048
        ours_path=folder/'ours.json';base_path=folder/'baseline.json'
        write_json(ours_path,candidate);write_json(base_path,baseline)
        protocol=dict(datasets=['uk'],models=['sage'],baselines=['dgl-uva'],repeats=1,warmup_epochs=1)
        state=dict(jobs=[dict(role='full',status='complete',out=str(path),method=method,
            dataset='uk',model='sage',repeat=0) for path,method in ((ours_path,'ours'),(base_path,'dgl-uva'))])
        summary=build_summary(protocol,state)
        assert summary['aggregates'][0]['steady_speedup']==1.
        assert summary['aggregates'][0]['net_speedup']==1.
        assert summary['aggregates'][0]['preparation_plus_net_speedup']==1.
        first=dict(full_jobs=[dict(command=['native','--dataset','uk'])])
        second=dict(full_jobs=[dict(command=['native','--dataset','uk','--method','morphgl'])])
        write_command_plan(folder,first)
        first_hash=file_sha(folder/'commands.json')
        archive=write_command_plan(folder,second)
        assert archive and file_sha(archive)==first_hash
        assert json.loads(archive.read_text())==first
        assert json.loads((folder/'commands.json').read_text())==second
        assert write_command_plan(folder,second) is None
    protocol=dict(source=str(ROOT),workspace=str(ROOT.parent),cache_gib=15.,dynamic_mib=256.,
        native_cpu_queue=48,salient_root='/source/salient',salient_extension_dir='/build/salient')
    case=dict(dataset='uk',model='sage',ours_trace='ours-trace.json',ours_smoke_trace='smoke.json',
        baseline_trace='baseline-trace.json',root_seed=123,policy_seed=42,cache=dict(feature_gib=12.))
    for method in ('ours',*BASELINES):
        cmd=command(protocol,case,method,Path('/tmp/new-result.json'))
        assert all(isinstance(x,str) for x in cmd)
        assert '--out' in cmd and '--root-seed' in cmd
        parsed=validate_command(cmd)
        if method=='ours':
            assert '--joint-chapters' in cmd and '--controllers' in cmd and 'ppo-resource' in cmd
        if method in ('morphgl','ducati'):
            assert 'joint_native_baseline.py' in cmd[2] and '--fixed-schedule' not in cmd
            assert parsed.method==method
            broken=list(cmd);index=broken.index('--method');del broken[index:index+2]
            rejected(lambda:validate_command(broken))
        if method=='salient':assert 'salient-native' in cmd
    case.update(tag='ogbn-papers100M-sage-r0',dataset='ogbn-papers100M',repeat=0)
    protocol.update(cases=[case],quality=True)
    auxiliary=auxiliary_commands(protocol,Path('/tmp/new-joint-campaign'))
    for item in auxiliary:
        assert all(isinstance(x,str) for x in item['command'])
        validate_command(item['command'])
    quality=next(item['command'] for item in auxiliary if item['role']=='quality')
    mixed=[Path(value) if index==0 or index==2 or value.endswith('.json') else value
        for index,value in enumerate(quality)]
    parsed=validate_command(mixed)
    assert parsed.model=='sage' and isinstance(parsed.inputs,Path) and isinstance(parsed.out,Path)
    broken=list(mixed);index=broken.index('--model');del broken[index:index+2]
    rejected(lambda:validate_command(broken))
    resume=check_resume(candidate,baseline)
    result=dict(status='passed',scope='Synthetic CPU fixtures only; no GPU context or training',
        partition_cases=21,paired_work_rejections=9,methods=len(BASELINES)+1,
        warmup_kept_in_net=True,summarizer_synthetic_ratios=True)
    result.update(required_native_method_regressions=2,child_cli_parse_checks=len(BASELINES)+1,
        old_command_plan_preserved=True,auxiliary_cli_parse_checks=len(auxiliary),
        pathlib_quality_arguments=True,resume=resume)
    write_json(args.out,result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
