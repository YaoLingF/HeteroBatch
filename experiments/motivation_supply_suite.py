"""Freeze and measure CPU/GPU supply imbalance; diagnostics, no efficacy gate."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from thesisgnn.paths import WORKSPACE, RESOURCES, data_root
from experiments.joint_suite import freeze, environment
from experiments.joint_protocol import cache_spec, file_sha, write_json, validate_command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', default=['uk','twitter','ogbn-papers100M'])
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--cache-gib', type=float, default=15.)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'supply-status.json').exists():
        raise FileExistsError('Use a new directory; preserve this diagnostic batch')
    source=out/'supply-source'
    freeze(source)
    env=environment(WORKSPACE,False,RESOURCES)
    env.update(TMPDIR=str(RESOURCES/'.cache/tmp'),PYTHONDONTWRITEBYTECODE='1')
    Path(env['TMPDIR']).mkdir(parents=True,exist_ok=True)
    jobs=[]
    for dataset in args.datasets:
        spec=cache_spec(data_root()/(dataset+'.cache'),args.cache_gib)
        trace=out/(dataset+'-supply-trace.json')
        cores=[14,14,4,14,4][:args.epochs]
        assert len(cores)==args.epochs
        write_json(trace,dict(phases=[dict(cores=c,feature_gib=spec['feature_gib']) for c in cores],
            diagnostic='Epoch0 warmup, repeated 14/4-helper conditions; affinity changes, no co-tenant load.'))
        target=out/(dataset+'-sage-supply.json')
        cmd=list(map(str,[WORKSPACE/'envs/morph/bin/python','-B',source/'adaptive.py',
            '--dataset',dataset,'--model','sage','--trace',trace,'--out',target,
            '--execution-space','shared','--controllers','fixed-cpu','fixed-gpu','fixed:24','ppo-resource',
            '--lookahead','16','--score-discard','16','--training-gaps','--root-seed','160001',
            '--policy-seed','2701','--feature-ceiling-gib',str(spec['feature_gib'])]))
        validate_command(cmd)
        jobs.append(dict(dataset=dataset,model='sage',command=cmd,out=str(target),trace=str(trace),cache=spec))
    protocol=dict(schema='motivation-supply-v1',source=str(source),source_sha256=file_sha(source/'snapshot-manifest.json'),
        jobs=jobs,epochs=args.epochs,warmup_epochs=1,
        scope='Three real graph topologies, SAGE only; fixed computation/cache per graph; sampler placement and live helper affinity vary.',
        semantics='CPU/GPU sampled subgraphs have matching fanout/work but are not guaranteed identical samples.',
        raw_time='Continuous training including first epoch; only steady summaries omit epoch0.',
        measurement='NVML busy percent and process CPU budget fraction; CUDA events include launch gaps/contenders; not physical SM occupancy.')
    write_json(out/'supply-protocol.json',protocol)
    state=dict(status='planned',pid=os.getpid(),jobs=[])
    write_json(out/'supply-status.json',state)
    if not args.execute:
        print(json.dumps(dict(status='planned',jobs=len(jobs),out=str(out))));return
    try:
        state['status']='running';write_json(out/'supply-status.json',state)
        for job in jobs:
            entry=dict(dataset=job['dataset'],status='running',started=time.time(),out=job['out'])
            state['jobs'].append(entry);write_json(out/'supply-status.json',state)
            with Path(job['out']).with_suffix('.driver.log').open('w') as log:
                result=subprocess.run(job['command'],env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError('Supply diagnostic failed: '+job['dataset']+'; preserve driver log')
            raw=json.loads(Path(job['out']).read_text())
            assert raw['status']=='complete' and not raw['source_changed_during_run']
            entry.update(status='complete',seconds=time.time()-entry['started'],sha256=file_sha(Path(job['out'])))
            write_json(out/'supply-status.json',state)
            print(json.dumps(entry),flush=True)
        state['status']='complete';write_json(out/'supply-status.json',state)
    except BaseException:
        state.update(status='failed',error=traceback.format_exc());write_json(out/'supply-status.json',state);raise


if __name__=='__main__':main()
