"""CPU checks: 117 child commands, strict pairing, C3 isolation and warmup math."""
import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from thesisgnn.paths import WORKSPACE
from experiments.supplement_protocol import profile_spec,metrics,verify_pair,arm
from experiments.supplement_suite import make_cases,child_command
from experiments.joint_protocol import validate_command,write_json
from experiments.summarize_supplement import summarize


def reject(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('Invalid experimental result was accepted')


def fixture(profile,seconds):
    spec=profile_spec(profile,'gcn')
    epochs=[dict(epoch=i,seconds=s,nodes=1024,batches=1,adam_steps=[i+1],cores=14,
        roots_sha256='root'+str(i),mean_loss=1.,gpu_peak_allocated=100,gpu_peak_reserved=200,
        input_pool_batches=0,records=[dict(mode='cpu',rho=0.)]) for i,s in enumerate(seconds)]
    a=dict(status='complete',controller=spec['controller'],epochs=epochs,net_seconds=sum(seconds)+1,
        final_checkpoint='/fixture/model.pt',final_checkpoint_sha256='checkpoint',
        updates=[dict(seconds=.1)] if spec['c1'] else [],
        initial_policy_digest='before' if spec['c1'] else None,
        final_policy_digest='after' if spec['c1'] else None)
    return dict(status='complete',source_changed_during_run=False,
        config=dict(profile=profile,model='gcn',dynamic_mib=spec['dynamic_mib'],backend=spec['backend'],fanouts=[15,10,5],max_batches=0),
        weights_sha256='weights',dataset_identity=dict(fixture=True),chapter_configuration=spec,
        preparation_seconds=3.,arms=[a])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    for model in ('gcn','sage','gat'):
        specs=[profile_spec(profile,model) for profile in ('base','c1','c1-c2')]
        assert [s['c1'] for s in specs]==[False,True,True]
        assert [s['c2'] for s in specs]==[False,False,True]
        assert all(s['backend']=='native' and not s['c3'] and not s['pool_inputs'] and not s['gat_normalizer'] for s in specs)
        assert [s['coupling_window'] for s in specs]==[0,0,16]
        full=profile_spec('full',model);assert full['c1'] and full['c2'] and full['c3']
    parsed=0
    with tempfile.TemporaryDirectory(prefix='supplement-protocol-') as folder:
        folder=Path(folder)
        import numpy as np
        for dataset in ('twitter', 'uk', 'ogbn-papers100M'):
            stub = folder / (dataset + '.cache')
            stub.mkdir()
            np.save(stub / 'x.npy', np.zeros((64, 8), dtype=np.float16))
            np.save(stub / 'y.npy', np.zeros(64, dtype=np.int64))
            np.save(stub / 'rowptr.npy', np.arange(65, dtype=np.int64))
        protocol=dict(workspace=str(WORKSPACE),source=str(ROOT),data_root=str(folder),
            datasets=['twitter','uk','ogbn-papers100M'],models=['gcn','sage','gat'],epochs=5,repeats=1,
            cache_gib=8.,dynamic_mib=256.,cpu_queue=16,gpu_buffer_size=10,
            salient_root='/fixture/author-salient',salient_extension_dir='/fixture/salient-binary')
        cases=make_cases(protocol,folder/'plan')
        counts={'ablation':0,'fanout':0}
        for case in cases:
            for label in case['labels']:
                command=child_command(protocol,case,label,folder/'unused.json')
                got=validate_command(command)
                assert got.fanouts==case['fanouts']
                if case['kind']=='ablation':assert got.profile==label
                if label=='dgl-uva':assert '--fixed-cache-gib' not in command
                parsed+=1;counts[case['kind']]+=1
        assert len(cases)==27 and counts==dict(ablation=27,fanout=90) and parsed==117
        base=fixture('base',[100.,8.,8.,8.,8.]);c1=fixture('c1',[100.,4.,4.,4.,4.]);c2=fixture('c1-c2',[100.,2.,2.,2.,2.])
        assert metrics(base,1)['mean_epoch_seconds']==8.
        assert metrics(base,1)['net_seconds']==133.
        verify_pair(base,c1);verify_pair(c1,c2)
        bad=copy.deepcopy(c1);bad['config']['fanouts']=[20,15,10];reject(lambda:verify_pair(base,bad))
        bad=copy.deepcopy(c1);bad['arms'][0]['epochs'][0]['adam_steps']=[2];reject(lambda:verify_pair(base,bad))
        bad=copy.deepcopy(c1);bad['weights_sha256']='different';reject(lambda:verify_pair(base,bad))
        bad=copy.deepcopy(c1);bad['config']['max_batches']=1;reject(lambda:verify_pair(base,bad))
        bad=copy.deepcopy(c1);bad['arms'][0]['updates']=[];reject(lambda:arm(bad))
        bad=copy.deepcopy(c1);bad['arms'][0]['epochs'][0]['input_pool_batches']=1;reject(lambda:arm(bad))
        case=cases[0];case=dict(case,labels=['base','c1','c1-c2'])
        state=dict(status='complete',jobs=[])
        for label,raw in zip(case['labels'],(base,c1,c2)):
            state['jobs'].append(dict(name=label,role='full',status='complete',case=case['tag'],label=label,
                kind='ablation',dataset=case['dataset'],model='gcn',repeat=0,fanouts=[15,10,5],
                out='/fixture/not-read.json',started=0.,ended=200.,metrics=metrics(raw,1)))
        summary=summarize(dict(protocol,cases=[case]),state,folder/'summary-test')
        row=summary['cumulative_contributions'][0]
        assert row['chapter3_incremental_speedup']==2 and row['chapter4_incremental_speedup']==2 and row['combined_c1_c2_speedup']==4
    record=dict(status='passed',scope='Synthetic CPU fixtures only; no graph data or GPU required.',
        formal_commands_parsed=parsed,formal_ablation_jobs=27,formal_fanout_jobs=90,
        cases=27,chapter5_isolated_for_all_three_models=True,negative_pairing_checks=6,
        warmup_retained_in_net=True,cumulative_incremental_math=True)
    write_json(args.out,record);print(json.dumps(record,indent=2))


if __name__=='__main__':main()
