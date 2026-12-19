"""Same-batch joint-system speed, quality and sampled-resource tables."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.joint_protocol import result_metrics,verify_work,write_json


def build_summary(protocol,state):
    jobs=[j for j in state['jobs'] if j['role']=='full']
    expected=len(protocol['datasets'])*len(protocol['models'])*protocol['repeats']*(len(protocol['baselines'])+1)
    if len(jobs)!=expected:raise ValueError('The complete planned matrix is required')
    runs=[];by_case={}
    for job in jobs:
        if job['status']!='complete':raise ValueError('Full job incomplete: '+job['name'])
        raw=json.loads(Path(job['out']).read_text())
        candidate=job['method']=='ours'
        metrics=result_metrics(raw,protocol['warmup_epochs'],candidate=candidate)
        row=dict(dataset=job['dataset'],model=job['model'],repeat=job['repeat'],
            method=job['method'],raw=job['out'],**metrics)
        runs.append(row)
        by_case.setdefault((job['dataset'],job['model'],job['repeat']),{})[job['method']]=(raw,row)
    comparisons=[]
    for case,methods in by_case.items():
        if 'ours' not in methods:raise ValueError('Missing joint candidate')
        candidate,metrics=methods['ours']
        if set(methods)!={'ours',*protocol['baselines']}:raise ValueError('Missing baseline in '+str(case))
        for name,(baseline,values) in methods.items():
            if name=='ours':continue
            audit=verify_work(candidate,baseline)
            comparisons.append(dict(dataset=case[0],model=case[1],repeat=case[2],baseline=name,
                steady_speedup=values['mean_epoch_seconds']/metrics['mean_epoch_seconds'],
                net_speedup=values['net_seconds']/metrics['net_seconds'],
                preparation_plus_net_speedup=values['preparation_plus_net_seconds']/metrics['preparation_plus_net_seconds'],
                work_audit=audit))
    aggregates=[]
    for dataset in protocol['datasets']:
        for model in protocol['models']:
            for name in protocol['baselines']:
                selected=[x for x in comparisons if (x['dataset'],x['model'],x['baseline'])==(dataset,model,name)]
                if len(selected)!=protocol['repeats']:raise ValueError('Missing repeat')
                aggregates.append(dict(dataset=dataset,model=model,baseline=name,
                    repeats=len(selected),**{key:math.exp(statistics.mean(math.log(x[key]) for x in selected))
                    for key in ('steady_speedup','net_speedup','preparation_plus_net_speedup')}))
    quality=[]
    expected_quality={(m,r) for m in protocol['models'] for r in range(protocol['repeats'])}
    if 'ogbn-papers100M' not in protocol['datasets'] or not protocol.get('quality',False):expected_quality=set()
    actual_quality={(j['model'],j['repeat']) for j in state['jobs'] if j['role']=='quality'}
    if actual_quality!=expected_quality:raise ValueError('The planned PA quality matrix is incomplete')
    for job in state['jobs']:
        if job['role']=='quality':
            raw=json.loads(Path(job['out']).read_text())
            if raw['status']!='complete':raise ValueError('Quality incomplete')
            quality.extend(dict(model=job['model'],repeat=job['repeat'],**row) for row in raw['rows'])
    return dict(status='complete',runs=runs,comparisons=comparisons,aggregates=aggregates,quality=quality)


def write_csv(path,rows):
    rows=[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in rows]
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True)
    args=parser.parse_args()
    protocol=json.loads((args.campaign/'protocol.json').read_text())
    state=json.loads((args.campaign/'status.json').read_text())
    result=build_summary(protocol,state)
    out=args.campaign/'summary';out.mkdir(exist_ok=True)
    write_json(out/'summary.json',result)
    for key in ('runs','comparisons','aggregates','quality'):write_csv(out/(key+'.csv'),result[key])
    lines=['# 三章联合系统：三图三模型同批对比','',
        '所有结果来自本次共同协议；分母是同时启用新版C1/C2及模型适用C3的实际运行。大于1表示本系统更快。','',
        '## 首轮预热后的稳态epoch时间比','',
        '| 图 | 模型 | '+' | '.join(protocol['baselines'])+' |',
        '|---|---|'+'---:|'*len(protocol['baselines'])]
    for dataset in protocol['datasets']:
        for model in protocol['models']:
            values=[next(x for x in result['aggregates'] if
                (x['dataset'],x['model'],x['baseline'])==(dataset,model,name)) for name in protocol['baselines']]
            lines.append('| '+dataset+' | '+model+' | '+' | '.join('%.3f×'%v['steady_speedup'] for v in values)+' |')
    lines+=['','## 包含首轮、原生profiling、在线学习和初始化的净时间比','',
        '| 图 | 模型 | '+' | '.join(protocol['baselines'])+' |',
        '|---|---|'+'---:|'*len(protocol['baselines'])]
    for dataset in protocol['datasets']:
        for model in protocol['models']:
            values=[next(x for x in result['aggregates'] if
                (x['dataset'],x['model'],x['baseline'])==(dataset,model,name)) for name in protocol['baselines']]
            lines.append('| '+dataset+' | '+model+' | '+' | '.join('%.3f×'%v['net_speedup'] for v in values)+' |')
    lines+=['','首轮仍更新模型/策略，连续训练不重置；仅从稳态统计中排除。净时间保留全部轮次及学习/规划成本。公共准备另列，准备加net见aggregates.csv。',
        '内容预算指缓存值/标签/邻接。目录、动态tag、输入池和模型工作区另报；DGL GPUCache为FP32，本系统为FP16，不声称总显存相等。',
        'MorphGL保留作者完整Profiler/Partitioner/Scheduler/Executor；为对齐Adam次数，仅将混合CPU分区边界向下对齐batch，记录原生执行重排。',
        'DUCATI为MorphGL随附作者双缓存/采样实现；SALIENT为独立作者artifact，非MorphGL兼容替代。',
        'CPU为16核预算归一化进程占用，GPU为NVML忙碌比例，PCIe为KB/s。资源及显存原值见runs.csv。',
        'UK/TW为合成特征/标签吞吐测试；PA单次末点不是多种子收敛或等精度加速证明。']
    if result['quality']:
        lines+=['','## PA共同评价器末点精度','',
            '| 模型 | 重复 | 方法 | 准确率/% | 验证节点 |','|---|---:|---|---:|---:|']
        for row in result['quality']:
            lines.append('| %s | %d | %s | %.4f | %d |'%(row['model'],row['repeat'],row['label'],100*row['accuracy'],row['nodes']))
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(str(out/'REPORT.md'),flush=True)


if __name__=='__main__':main()
