"""CPU-only contracts for cumulative chapter ablations and fanout sensitivity."""
import math
from experiments.joint_protocol import result_metrics

METHODS = ('dgl-uva', 'ducati', 'salient', 'morphgl', 'ours')
PROFILES = ('base', 'c1', 'c1-c2', 'full')
FANOUTS = ((10, 5, 5), (20, 10, 5))


def profile_spec(profile, model, dynamic_mib=256.):
    if profile not in PROFILES or model not in ('sage', 'gcn', 'gat'):
        raise ValueError('Unknown chapter profile or model')
    if not math.isfinite(dynamic_mib) or dynamic_mib < 0:
        raise ValueError('Dynamic value reservation must be finite and nonnegative')
    c1, c2, c3 = profile != 'base', profile in ('c1-c2', 'full'), profile == 'full'
    if c2 and dynamic_mib <= 0:
        raise ValueError('Enabled C2 needs a positive dynamic value reservation')
    return dict(c1=c1, c2=c2, c3=c3,
        controller='ppo-resource' if c1 else 'fixed-cpu-shared',
        backend={'sage':'direct', 'gcn':'guarded', 'gat':'native'}[model] if c3 else 'native',
        coupling_window=16 if c2 else 0, cache_mode='future' if c2 else 'off',
        dynamic_mib=float(dynamic_mib) if c2 else 0.,
        pool_inputs=c3 and model == 'gcn', private_reclaim=c3 and model == 'gcn',
        gat_normalizer=c3 and model == 'gat')


def arm(raw):
    if raw.get('status') != 'complete' or raw.get('source_changed_during_run'):
        raise ValueError('Incomplete result or source changed during measurement')
    if 'arms' not in raw:
        return raw
    profile=raw['config'].get('profile')
    expected=profile_spec(profile,raw['config']['model'],raw['config']['dynamic_mib'])
    if raw.get('chapter_configuration') != expected:
        raise ValueError('Chapter switches do not match the planned profile')
    if len(raw['arms']) != 1:
        raise ValueError('Exactly one measured controller is required')
    result=raw['arms'][0]
    if result['status'] != 'complete' or result['controller'] != expected['controller']:
        raise ValueError('Wrong or incomplete controller')
    if not expected['c3']:
        if raw['config']['backend'] != 'native':
            raise ValueError('C3 computation leaked into the cumulative ablation')
        if any(e.get('input_pool_batches',0) or e.get('normalizer_invocations',0)
               for e in result['epochs']):
            raise ValueError('C3 pooling/normalizer leaked into the ablation')
    if expected['c1']:
        if not result.get('updates') or result['initial_policy_digest']==result.get('final_policy_digest'):
            raise ValueError('Online PPO did not perform a real parameter update')
    elif result.get('updates') or result.get('initial_policy_digest') is not None:
        raise ValueError('Base unexpectedly uses a learned controller')
    return result


def metrics(raw, warmup):
    selected=arm(raw)
    flat=dict(raw, **selected)
    result=result_metrics(flat,warmup,candidate=False)
    epochs=selected['epochs'][warmup:]
    result['throughput_roots_s']=sum(e['nodes'] for e in epochs)/sum(e['seconds'] for e in epochs)
    result['mean_loss']=sum(e['mean_loss'] for e in epochs)/len(epochs)
    if 'arms' in raw:
        records=[r for e in epochs for r in e['records']]
        result['gpu_sampling_fraction']=sum(r['mode']=='gpu' for r in records)/len(records)
        result['mean_cpu_cold_fraction']=sum(r['rho'] for r in records)/len(records)
        hits=sum(e.get('cache_statistics',{}).get('cache_hits',0) for e in epochs)
        misses=sum(e.get('cache_statistics',{}).get('cache_uva_misses',0) for e in epochs)
        result['dynamic_cache_hit_rate']=hits/(hits+misses) if hits+misses else None
        result['ppo_update_seconds']=selected.get('policy_update_seconds',0.)
    return result


def verify_pair(left, right):
    a,b=arm(left),arm(right)
    for raw in (left,right):
        if raw['config'].get('max_batches') or raw.get('qualification_only'):
            raise ValueError('A partial smoke/qualification result cannot enter the main table')
    if left['weights_sha256'] != right['weights_sha256']:
        raise ValueError('Initial model weights differ')
    if left['dataset_identity'] != right['dataset_identity']:
        raise ValueError('Prepared dataset differs')
    if left['config']['fanouts'] != right['config']['fanouts']:
        raise ValueError('Fanout mismatch, including root-to-outer-hop ordering')
    if len(a['epochs']) != len(b['epochs']):
        raise ValueError('Epoch counts differ')
    for ea,eb in zip(a['epochs'],b['epochs']):
        for key in ('nodes','batches','roots_sha256','adam_steps','cores'):
            if ea[key] != eb[key]:
                raise ValueError('Training work differs: '+key)
    return dict(equal_initial_weights=True,equal_dataset=True,equal_fanouts=True,
        equal_root_membership_and_adam_steps=True,
        ordered_sampled_graphs_identical=False)
