"""Report measured cumulative contributions and fanout results, retaining failures."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.joint_protocol import file_sha,write_json
from experiments.supplement_protocol import metrics,verify_pair,METHODS


def csvwrite(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k,v in row.items() if not isinstance(v,(dict,list))))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def summarize(protocol,state,campaign,verify_raw=False):
    campaign=Path(campaign);out=campaign/'summary';out.mkdir(parents=True,exist_ok=True)
    jobs=[j for j in state['jobs'] if j['role']=='full']
    rows=[];cases={};raw={};failures=[]
    for j in jobs:
        if j['status']!='complete':
            failures.append(dict(name=j['name'],status=j['status'],out=j['out'],error=j.get('error')));continue
        values=j['metrics']
        if verify_raw:
            path=Path(j['out'])
            if file_sha(path)!=j['sha256']:raise ValueError('Changed result: '+str(path))
            r=json.loads(path.read_text());values=metrics(r,protocol['warmup']);raw[j['name']]=r
            for key in ('mean_epoch_seconds','net_seconds','preparation_plus_net_seconds'):
                if values[key]!=j['metrics'][key]:raise ValueError('Stored timing differs: '+j['name'])
        row={k:j[k] for k in ('kind','case','dataset','model','repeat','label','fanouts')}
        row.update(fanout='-'.join(map(str,j['fanouts'])),raw=j['out'],
            process_wall_seconds=j['ended']-j['started'],**values)
        rows.append(row);cases.setdefault(j['case'],{})[j['label']]=(j,row)
    contributions=[];ratios=[];paired=0
    for case in protocol['cases']:
        selected=cases.get(case['tag'],{})
        required=('base','c1','c1-c2') if case['kind']=='ablation' else METHODS
        if set(selected)!=set(required):continue
        if verify_raw:
            first=raw[selected[required[0]][0]['name']]
            for name in required[1:]:verify_pair(first,raw[selected[name][0]['name']]);paired+=1
        meta={k:case[k] for k in ('dataset','model','repeat','fanouts')}
        meta['fanout']='-'.join(map(str,case['fanouts']))
        if case['kind']=='ablation':
            base,c1,c2=(selected[name][1] for name in required)
            contributions.append(dict(**meta,
                base_seconds=base['mean_epoch_seconds'],c1_seconds=c1['mean_epoch_seconds'],c1_c2_seconds=c2['mean_epoch_seconds'],
                chapter3_incremental_speedup=base['mean_epoch_seconds']/c1['mean_epoch_seconds'],
                chapter4_incremental_speedup=c1['mean_epoch_seconds']/c2['mean_epoch_seconds'],
                combined_c1_c2_speedup=base['mean_epoch_seconds']/c2['mean_epoch_seconds'],
                chapter3_net_speedup=base['net_seconds']/c1['net_seconds'],
                chapter4_net_speedup=c1['net_seconds']/c2['net_seconds']))
        else:
            ours=selected['ours'][1]
            for name in METHODS:
                v=selected[name][1]
                ratios.append(dict(**meta,method=name,epoch_seconds=v['mean_epoch_seconds'],
                    speedup_ours_vs_method=v['mean_epoch_seconds']/ours['mean_epoch_seconds'],
                    net_speedup_ours_vs_method=v['net_seconds']/ours['net_seconds']))
    quality=[]
    for j in state['jobs']:
        if j['role']=='quality' and j['status']=='complete':
            q=json.loads(Path(j['out']).read_text())
            if q['status']!='complete':raise ValueError('Incomplete PA evaluation')
            quality.extend(dict(case=j['case'],**r) for r in q['rows'])
    expected=sum(len(c['labels']) for c in protocol['cases'])
    summary=dict(status=state.get('status','running'),completed_formal_jobs=len(rows),expected_formal_jobs=expected,
        raw_sha_verified=verify_raw,paired_work_audits=paired,runs=rows,
        cumulative_contributions=contributions,fanout_comparisons=ratios,quality=quality,failures=failures)
    write_json(out/'summary.json',summary)
    for filename,data in [('runs.csv',rows),('ablation.csv',[r for r in rows if r['kind']=='ablation']),
                          ('cumulative_contributions.csv',contributions),('fanout_runs.csv',[r for r in rows if r['kind']=='fanout']),
                          ('fanout_speedups.csv',ratios),('pa_endpoints.csv',quality),('failures.csv',failures)]:
        csvwrite(out/filename,data)
    title = '三图 fanout 敏感性实验' if protocol.get('fanout_only') else '三图补充实验：累加消融与 fanout 敏感性'
    lines=['# '+title,'',
        '**正式任务完成：%d/%d；状态：%s。**'%(len(rows),expected,state.get('status','running')),
        '', '五轮连续训练，第一轮用于预热，稳态取后四轮均值。净时间保留全部轮次、PPO 更新和作者 profiling。准备时间和进程墙钟时间单列。']
    if not protocol.get('fanout_only'):
        lines+=['','## 累加消融（第5章优化统一关闭）','',
            '| 图 | 模型 | 重复 | 基础底座 秒/轮 | +第3章 秒/轮 | +第3、4章 秒/轮 | 第3章增量 | 第4章增量 | 累计加速 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in contributions:
            lines.append('| %s | %s | %d | %.4f | %.4f | %.4f | %.3f× | %.3f× | %.3f× |'%(
                r['dataset'],r['model'],r['repeat'],r['base_seconds'],r['c1_seconds'],r['c1_c2_seconds'],
                r['chapter3_incremental_speedup'],r['chapter4_incremental_speedup'],r['combined_c1_c2_speedup']))
        lines+=['','基础底座使用共同的C++采样、UVA和有界异步流水线，固定CPU采样及GPU-UVA冷供给。C1启用持续在线PPO。C2再加入W16 CPU采样及引用感知准入，动态区从相同特征容量内划出。',
            '第4章增量以已启用第3章为条件，M1/M2通用实现属于共同底座。三档均用原生模型计算，关闭直接首层聚合、GCN输入池及GAT归一化融合。']
    lines+=['','## 两档 fanout：五种方法稳态秒/轮','',
        '| 图 | 模型 | fanout（根向外） | 重复 | '+' | '.join(METHODS)+' |',
        '|---|---|---|---:|'+'---:|'*len(METHODS)]
    for case in protocol['cases']:
        if case['kind']!='fanout':continue
        methods=cases.get(case['tag'],{})
        def cell(method):
            if method in methods:return '%.4f'%methods[method][1]['mean_epoch_seconds']
            failed=next((j for j in jobs if j['case']==case['tag'] and j['label']==method),None)
            return '失败' if failed and failed['status']=='failed' else '待完成'
        lines.append('| %s | %s | %s | %d | %s |'%(case['dataset'],case['model'],str(case['fanouts']),case['repeat'],' | '.join(cell(m) for m in METHODS)))
    lines+=['','## 本文系统相对各方法的加速比','',
        '| 图 | 模型 | fanout | 重复 | 方法 | baseline/ours | 含初始化净时间比 |',
        '|---|---|---|---:|---|---:|---:|']
    for r in ratios:
        if r['method']!='ours':lines.append('| %s | %s | %s | %d | %s | %.3f× | %.3f× |'%(
            r['dataset'],r['model'],r['fanout'],r['repeat'],r['method'],r['speedup_ours_vs_method'],r['net_speedup_ours_vs_method']))
    lines+=['','fanout对比中的本文系统启用三章；所有采样器实际接收相同根向外fanout，DGL/DUCATI接口转换层序。各轮根节点集合、batch数、Adam更新次数、初始权重及数据身份进行配对检查。',
        '缓存内容上限 %.2f GiB；SALIENT/MorphGL CPU队列统一 %d，MorphGL Scheduler buffer输入 %d。不是未修改的作者默认参数复现。'%(
            protocol['cache_gib'],protocol['cpu_queue'],protocol['gpu_buffer_size']),
        '各fanout共享已有prepared热度统计，未按fanout重新预采样排名；作者在线profiling与PPO学习照常运行并计时。',
        'CPU为16核预算归一化进程占用，GPU为NVML忙碌比例，PCIe为采样KB/s，原始值和显存峰值见runs.csv；它们不是物理带宽利用率或SM占用率。',
        'UK/Twitter为真实拓扑、合成特征与标签；PA若启用评价则为共同采样验证末点，五轮不代表完整收敛。单进程重复不构成跨种子置信区间。',
        '失败任务保留原始JSON、driver.log和重试attempt，不使用历史分母、不把OOM或失败当作无限加速比。']
    if failures:
        lines+=['','## 尚未完成/失败任务','']+[f"- {r['name']}: {r['status']}，{r['error']}" for r in failures]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--verify-raw',action='store_true');args=p.parse_args()
    result=summarize(json.loads((args.campaign/'protocol.json').read_text()),json.loads((args.campaign/'status.json').read_text()),args.campaign,args.verify_raw)
    print(json.dumps({k:result[k] for k in ('status','completed_formal_jobs','expected_formal_jobs','raw_sha_verified')}))


if __name__=='__main__':main()
