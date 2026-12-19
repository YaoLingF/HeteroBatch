"""Summarize completed probes and draw exportable motivation figures."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[1]
SHORT={'uk':'UK','twitter':'TW','ogbn-papers100M':'PA'}
CONTROLS={'fixed-cpu':'CPU sampling','fixed-gpu':'GPU sampling','fixed:24':'Fixed mixed','ppo-resource':'Online PPO'}


def read_csv(path):return list(csv.DictReader(path.open()))
def mean(values):
    values=[v for v in values if v is not None and math.isfinite(v)]
    return st.mean(values) if values else None
def write_csv(path,rows):
    with path.open('w',newline='') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,default=ROOT/'results/motivation')
    a=p.parse_args();out=a.campaign.resolve();fig=out/'figures';fig.mkdir(exist_ok=True)
    for name in ('supply-status.json','cache/cache-status.json','memory/memory-status.json'):
        assert json.loads((out/name).read_text())['status']=='complete',name
    epochs=[];curves=[];comparisons=[];sources=[]
    for path in sorted(out.glob('*-sage-supply.json')):
        raw=json.loads(path.read_text());assert raw['status']=='complete' and not raw['source_changed_during_run']
        dataset=raw['config']['dataset'];nets={v['controller']:v['net_seconds'] for v in raw['arms']}
        sources.append(path)
        for baseline in ('fixed-cpu','fixed-gpu','fixed:24'):
            comparisons.append(dict(dataset=dataset,baseline=baseline,ppo_net_seconds=nets['ppo-resource'],
                baseline_net_seconds=nets[baseline],baseline_over_ppo_net=nets[baseline]/nets['ppo-resource']))
        for arm in raw['arms']:
            for e in arm['epochs']:
                rec=e['records'];samples=[s for s in e['resource_samples'] if s]
                train=sum(r.get('train_ms',0) for r in rec)
                gap=sum(r.get('train_stream_gap_ms',0) for r in rec)
                wait=sum(r.get('device_input_wait_ms',0) for r in rec)
                epochs.append(dict(dataset=dataset,controller=arm['controller'],epoch=e['epoch'],warmup=e['epoch']==0,
                    cores=e['cores'],batches=e['batches'],seconds=e['seconds'],ms_per_batch=1000*e['seconds']/e['batches'],
                    roots_per_second=e['nodes']/e['seconds'],
                    cpu_budget_pct=mean([s.get('process_cpu_budget_pct') for s in samples]),
                    process_cpu_cores=mean([s.get('process_cpu_cores') for s in samples]),
                    gpu_busy_pct=mean([s.get('gpu_util_pct') for s in samples]),
                    pcie_rx_kb_s=mean([s.get('pcie_rx_kb_s') for s in samples]),
                    host_input_wait_ms_per_batch=st.mean(r.get('host_input_wait_ms',0) for r in rec),
                    train_event_ms_per_batch=train/len(rec),
                    train_stream_gap_ms_per_batch=gap/max(1,len(rec)-1),
                    stream_nontraining_interval_fraction=(gap+wait)/max(1e-12,train+gap+wait),
                    gpu_sampling_fraction=sum(r['mode']=='gpu' for r in rec)/len(rec),
                    policy_updates=len(arm.get('updates',[]))))
                if e['epoch'] in (1,2):
                    for sample in samples:
                        curves.append(dict(dataset=dataset,controller=arm['controller'],cores=e['cores'],epoch=e['epoch'],
                            t=sample['monotonic']-e['start_monotonic'],cpu_pct=sample.get('process_cpu_budget_pct'),
                            gpu_pct=sample.get('gpu_util_pct'),pcie_rx_kb_s=sample.get('pcie_rx_kb_s')))
    grouped=[]
    for dataset in SHORT:
        for controller in CONTROLS:
            for cores in (14,4):
                subset=[r for r in epochs if r['dataset']==dataset and r['controller']==controller and r['cores']==cores and not r['warmup']]
                keys=('seconds','ms_per_batch','roots_per_second','cpu_budget_pct','gpu_busy_pct',
                    'host_input_wait_ms_per_batch','train_event_ms_per_batch','stream_nontraining_interval_fraction','gpu_sampling_fraction')
                grouped.append(dict(dataset=dataset,controller=controller,cores=cores,epochs=len(subset),
                    **{k:mean([r[k] for r in subset]) for k in keys}))
    write_csv(out/'supply-epochs.csv',epochs);write_csv(out/'supply-summary.csv',grouped)
    write_csv(out/'supply-ppo-net-comparisons.csv',comparisons);write_csv(out/'supply-single-run-curves.csv',curves)
    cache=read_csv(out/'cache/cache-summary.csv');horizons=read_csv(out/'cache/cache-reuse-horizons.csv')
    memory=read_csv(out/'memory/memory-summary.csv');paired=[];memory_mean=[]
    for dataset in SHORT:
        for kind in ('sage','gcn','gat'):
            for sample in ('0','1','2'):
                rows=[r for r in memory if r['dataset']==dataset and r['model']==kind and r['sample']==sample]
                native=next(r for r in rows if r['variant']=='native');opt=next(r for r in rows if r['variant']!='native')
                paired.append(dict(dataset=dataset,model=kind,sample=int(sample),optimized_variant=opt['variant'],
                    source_nodes=int(native['source_nodes']),input_reference_mib=int(native['dense_input_reference_bytes'])/2**20,
                    input_saved_mib=(int(native['materialized_input_bytes'])-int(opt['materialized_input_bytes']))/2**20,
                    native_incremental_peak_mib=int(native['incremental_peak_bytes'])/2**20,
                    optimized_incremental_peak_mib=int(opt['incremental_peak_bytes'])/2**20,
                    incremental_peak_saved_mib=(int(native['incremental_peak_bytes'])-int(opt['incremental_peak_bytes']))/2**20,
                    native_full_input_shaped_saved_new_mib=int(native['full_input_shaped_saved_new_bytes'])/2**20,
                    optimized_full_input_shaped_saved_new_mib=int(opt['full_input_shaped_saved_new_bytes'])/2**20))
            subset=[r for r in paired if r['dataset']==dataset and r['model']==kind]
            keys=[k for k in subset[0] if k.endswith('_mib')]
            memory_mean.append(dict(dataset=dataset,model=kind,shape_samples=len(subset),
                **{k:st.mean(r[k] for r in subset) for k in keys}))
    write_csv(out/'memory-paired.csv',paired);write_csv(out/'memory-mean.csv',memory_mean)
    plot(fig,grouped,curves,cache,horizons,memory_mean)
    ch3=table(['图','helper核','配置','ms/batch','CPU/%','GPU/%','训练流非训练间隔/%'],
        [[SHORT[r['dataset']],r['cores'],CONTROLS[r['controller']],f"{r['ms_per_batch']:.2f}",f"{r['cpu_budget_pct']:.1f}",f"{r['gpu_busy_pct']:.1f}",f"{100*r['stream_nontraining_interval_fraction']:.1f}"] for r in grouped])
    ch4=table(['图','W','参考策略','未复用准入/%','冷请求命中/%'],
        [[SHORT[r['dataset']],r['window'],r['policy'],f"{100*float(r['zero_hit_closed_probability']):.2f}",f"{100*float(r['hit_rate']):.2f}"] for r in cache if r['dynamic_mib']=='256'])
    ch5=table(['图','模型','原生增量峰值/MiB','优化增量峰值/MiB','峰值减少/MiB','输入减少/MiB'],
        [[SHORT[r['dataset']],r['model'].upper(),f"{r['native_incremental_peak_mib']:.2f}",f"{r['optimized_incremental_peak_mib']:.2f}",f"{r['incremental_peak_saved_mib']:+.2f}",f"{r['input_saved_mib']:+.2f}"] for r in memory_mean])
    report='''# 第三、四、五章：新增瓶颈实验

这些是解释设计动机的诊断数据。第三章实测训练，第四章真实请求离线参考回放，第五章固定真实子图的单步计算探针。三者的时间、概率、显存口径不同，不能拼接成新的整系统加速比。

## 第三章：资源不平衡与执行位置交叉

三图GraphSAGE、四个控制器、每个5个连续epoch，第一轮预热。后4轮helper亲和数为14/4/14/4；缓存容量、模型后端、训练工作和fanout固定。每个资源条件的两轮来自同一run，不是两次独立重复。曲线每组仅一个run，图例只标CPU/GPU。

GPU为NVML忙碌比例；CPU为16核预算归一化进程占用。在4-helper条件下，低CPU百分比部分由外部亲和限制直接造成，不能全部归为调度浪费。训练流非训练间隔包括GPU准备、CPU发射间隙、供给等待等，不是整卡GPU空闲率。高GPU忙碌也可能来自采样而非模型训练，需同时查看每批时间和训练事件。

'''+ch3+'''
该实验可证明执行位置随资源变化存在交叉，并量化两个端点的资源闲置/争用；不能仅据此证明PPO优于所有规则。`supply-ppo-net-comparisons.csv`保留本次PPO全部净时间反例；已完成的PPO同架构学习消融在`../chapter3/`。

## 第四章：缓存准入后未复用概率

使用当前keyed采样器，在三张图上完整采一轮，W1/W16各一份请求轨迹，fanout从根向外为15/10/5，batch=1024，epoch=1、根序种子167920。15GiB总内容预算中保留原2GiB邻接和标签，特征区划出256MiB动态容量；按相同静态成员识别冷行。轨迹为真实采样节点，不读取或伪造特征值。

定义一个缓存生命周期为一次准入到被淘汰或真实epoch边界清空。若期间没有发生命中，则计为未复用：

`P_unused = (零命中淘汰生命周期 + 零命中epoch清空生命周期) / 全部准入生命周期`。

回放是完全相联、批次先读取再准入的LRU参考，容量64/256MiB；两种容量固定同一静态成员，不把少用的动态空间回填静态区，以单独观察容量作用。`batch-lru-future16-reference`通过已经生成的轨迹获知16批内后续请求，是明确的理想参考；它没有模拟当前C2四路组相联、已就绪请求目录和机会锁的时序。因此不能把这些概率冠为MorphGL、DGL或实际C2的浪费率，也不能把理想参考的收益写成实测端到端收益。

'''+ch4+'''
有限H的后续不复用概率见`cache/cache-reuse-horizons.csv`，计算时排除末尾不足H批的请求。完整轮的缓存清空使生命周期闭合；若用户用max-batches做前缀诊断，末尾仍驻留条目明确右删失。逻辑写入MiB不是物理HBM或PCIe字节。

这一实验说明：近期发生过冷访问不代表值得准入；W16可提高潜在重用，但容量和替换仍会使“将来有需求”的条目在命中前被淘汰。实际C2维护开销、静态容量损失和负结果见`../chapter4/`，不得略去。

## 第五章：输入物化、规范化副本与保存状态

每图选择真实一轮根序的首批、中间批和末批，在相同采样结果、初值和标签下比较native与该模型适用的当前C3：SAGE direct、GCN owned、GAT normalizer。共27个配对子图、54个测量条件，每条件先独立预热。末批可能不是1024根，因此图中均值反映三种真实形状，不是多种子置信区间。

固定全UVA输入，禁用持久特征值缓存和整个训练流水线，以分离计算状态；公共拓扑、寻址表及模型基线先记录。增量峰值=Torch allocated峰值−输入准备前allocated。该峰值不是整卡NVML峰值。saved-tensors统计按底层storage去重，只记元数据、不额外保留Tensor；保存张量字节和分阶段allocated不可相加为峰值。

'''+ch5+'''
SAGE比较是否绕过完整FP32输入；GCN比较规范化结果是否另占一个输入大小的storage；GAT归一化融合可能加速但不一定省显存，应保留实测符号。`memory/memory-saved-tensors.csv`给出保存状态形状和storage，`memory/memory-stages.csv`给出输入/前向/反向/Adam阶段，`memory/memory-numerics.csv`保留逐配对误差；单步误差检查不是20轮收敛证明。

现有固定供给的整系统GCN三重复消融和GAT20轮质量在`../chapter5/`。只有真实可回收的容量转化为更大缓存或更大训练工作时，局部显存节省才可能形成额外吞吐；这里不预设这一收益。
'''
    (out/'REPORT.md').write_text(report)
    (out/'README.md').write_text('''# 三章motivation实测与复现

先读[结果和边界](REPORT.md)。表格：supply-summary.csv、cache/cache-summary.csv、memory-paired.csv。独立图在figures，提供PNG/PDF/SVG。

从code目录执行，输出使用新目录；这些命令会占用真实CPU/GPU资源：

```bash
bash scripts/python.sh experiments/motivation_supply_suite.py --out results/motivation_new --execute
bash scripts/python.sh experiments/motivation_cache.py --out results/motivation_new/cache --keep-trace
bash scripts/python.sh experiments/motivation_memory.py --out results/motivation_new/memory
python3 -B experiments/summarize_motivation.py --campaign results/motivation_new
```

供给实验冻结源码；缓存与显存探针代码SHA记录在各自status，涉及的运行时保持当前实现。所有探针使用共享资源锁，不互相挤占。缓存原始冷ID、边界及输入行数保存在npz，可独立回放；不含特征值和标签。三图数据和环境资源仍按code原有README定位。

供给raw JSON和source/快照保留在本目录。缓存离线参考不能当作实际GPU缓存，显存单步探针不能当作端到端速度或真实精度实验。未通过的数值配对保留，不删除。
''')
    for path in (out/'cache').glob('*-cache.json'):sources.append(path)
    for folder in ('cache','memory'):
        sources.extend((out/folder).glob('*.csv'));sources.append(out/folder/(folder+'-status.json'))
    (out/'summary.json').write_text(json.dumps(dict(status='complete',supply_epochs=len(epochs),supply_comparisons=comparisons,
        cache_reference_conditions=len(cache),real_block_pairs=len(paired),
        source_sha256={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        scope='Motivation diagnostics only; performance/quality main evidence is separately indexed.'),indent=2)+'\n')
    print(json.dumps(dict(status='complete',out=str(out),supply_epochs=len(epochs),cache_conditions=len(cache),memory_pairs=len(paired))))


def plot(folder,grouped,curves,cache,horizons,memory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
    def save(name,fig):
        fig.tight_layout()
        for suffix in ('png','pdf','svg'):fig.savefig(folder/(name+'.'+suffix),dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.3))
    for ax,dataset in zip(axes,SHORT):
        for controller in CONTROLS:
            rows=sorted((r for r in grouped if r['dataset']==dataset and r['controller']==controller),key=lambda r:r['cores'])
            ax.plot([r['cores'] for r in rows],[r['ms_per_batch'] for r in rows],'-o',label=CONTROLS[controller])
        ax.set(title=SHORT[dataset],xlabel='Helper CPU cores',ylabel='Wall ms / batch',xticks=[4,14]);ax.grid(alpha=.2)
    axes[-1].legend(fontsize=7);save('ch3_execution_location_crossover',fig)
    for dataset in SHORT:
        fig,axes=plt.subplots(2,4,figsize=(13,5),squeeze=False)
        for row,cores in enumerate((14,4)):
            for col,controller in enumerate(CONTROLS):
                ax=axes[row,col];points=[r for r in curves if r['dataset']==dataset and r['controller']==controller and r['cores']==cores]
                ax.plot([r['t'] for r in points],[r['cpu_pct'] for r in points],label='CPU',lw=.9)
                ax.plot([r['t'] for r in points],[r['gpu_pct'] for r in points],label='GPU',lw=.9)
                ax.set(title=CONTROLS[controller]+f', {cores} helpers',xlabel='Epoch time / s',ylabel='Utilization / %',ylim=(0,105));ax.grid(alpha=.2)
        axes[0,0].legend();save('ch3_utilization_'+SHORT[dataset],fig)
    fig,ax=plt.subplots(figsize=(10,3.5));x=np.arange(6)
    categories=[(d,w) for d in SHORT for w in ('1','16')]
    for k,policy in enumerate(('batch-lru-all','batch-lru-future16-reference')):
        y=[100*float(next(r['zero_hit_closed_probability'] for r in cache if r['dataset']==d and r['window']==w and r['dynamic_mib']=='256' and r['policy']==policy)) for d,w in categories]
        ax.bar(x+(k-.5)*.36,y,.36,label='All admissions / batch-LRU' if k==0 else 'Future16 / ideal reference')
    ax.set(xticks=x,xticklabels=[SHORT[d]+' W'+w for d,w in categories],ylabel='Zero-hit cache lifetimes / %',ylim=(0,105));ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
    save('ch4_unused_cache_lifetimes',fig)
    fig,axes=plt.subplots(1,3,figsize=(10,3.2))
    for ax,d in zip(axes,SHORT):
        for w in ('1','16'):
            r=sorted((r for r in horizons if r['dataset']==d and r['window']==w),key=lambda r:int(r['horizon_batches']))
            ax.plot([int(v['horizon_batches']) for v in r],[100*float(v['probability']) for v in r],'-o',label='W'+w)
        ax.set(title=SHORT[d],xlabel='Following batches H',ylabel='No reuse within H / %',ylim=(0,105));ax.legend();ax.grid(alpha=.2)
    save('ch4_cold_reuse_horizons',fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.3))
    for ax,kind in zip(axes,('sage','gcn','gat')):
        r=[next(r for r in memory if r['dataset']==d and r['model']==kind) for d in SHORT];x=np.arange(3)
        ax.bar(x-.18,[v['native_incremental_peak_mib'] for v in r],.36,label='Native')
        ax.bar(x+.18,[v['optimized_incremental_peak_mib'] for v in r],.36,label='Current C3')
        ax.set(title=kind.upper(),xticks=x,xticklabels=list(SHORT.values()),ylabel='Torch incremental peak / MiB');ax.grid(axis='y',alpha=.2)
    axes[0].legend();save('ch5_compute_incremental_memory',fig)
    fig,ax=plt.subplots(figsize=(7,3.3));r=[next(r for r in memory if r['dataset']==d and r['model']=='gcn') for d in SHORT];x=np.arange(3)
    ax.bar(x-.18,[v['native_full_input_shaped_saved_new_mib'] for v in r],.36,label='Native GCN')
    ax.bar(x+.18,[v['optimized_full_input_shaped_saved_new_mib'] for v in r],.36,label='Owned GCN')
    ax.set(xticks=x,xticklabels=list(SHORT.values()),ylabel='Separate input-shaped saved storage / MiB');ax.legend();ax.grid(axis='y',alpha=.2)
    save('ch5_gcn_duplicate_normalized_input',fig)


if __name__=='__main__':main()
