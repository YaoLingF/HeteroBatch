"""Small, CPU-only protocol/report helpers for the combined chapter suite."""
import argparse
import ast
from contextlib import redirect_stderr
import hashlib
import io
import json
import math
from pathlib import Path
import statistics


BASELINES = ('morphgl', 'ducati', 'salient', 'pyg', 'dgl-uva', 'dgl-uva-nocache')
DATASETS = ('uk', 'twitter', 'ogbn-papers100M')
MODELS = ('sage', 'gcn', 'gat')


def validate_command(command):
    """Parse a child CLI from its source without importing a GPU framework.

    Unlike --help, this enforces required arguments, values, choices and nargs.
    The suite only uses ordinary literal argparse declarations in these files.
    """
    # Match the subprocess boundary: entry points and path-valued arguments
    # may be pathlib objects, whereas argparse indexes every argument as text.
    command=list(map(str,command))
    if len(command)<3 or command[1]!='-B':
        raise ValueError('Expected an explicit interpreter, -B and Python entry point')
    entry=Path(command[2])
    source=entry.parent/'thesisgnn/cli/adaptive.py' if entry.name=='adaptive.py' else entry
    parser=argparse.ArgumentParser(prog=entry.name,add_help=False)
    types={'int':int,'float':float,'str':str,'Path':Path}
    constants={'DATASETS':DATASETS,'MODELS':MODELS}
    for node in ast.walk(ast.parse(source.read_text(),filename=str(source))):
        if not (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument'):
            continue
        flags=[ast.literal_eval(arg) for arg in node.args]
        kwargs={}
        for item in node.keywords:
            if item.arg=='type':
                if not isinstance(item.value,ast.Name) or item.value.id not in types:
                    raise ValueError('Unsupported CLI argument type: '+str(source))
                kwargs['type']=types[item.value.id]
            elif item.arg in ('required','action','nargs','choices'):
                if isinstance(item.value,ast.Name) and item.value.id in constants:
                    kwargs[item.arg]=constants[item.value.id]
                else:
                    kwargs[item.arg]=ast.literal_eval(item.value)
        parser.add_argument(*flags,**kwargs)
    errors=io.StringIO()
    try:
        with redirect_stderr(errors):
            return parser.parse_args(command[3:])
    except SystemExit as error:
        raise ValueError('Invalid child command: '+errors.getvalue().strip()) from error


def cache_spec(data_path, content_gib, adjacency_gib=2.):
    import numpy as np
    path = Path(data_path)
    x = np.load(path / 'x.npy', mmap_mode='r')
    y = np.load(path / 'y.npy', mmap_mode='r')
    row = np.load(path / 'rowptr.npy', mmap_mode='r')
    n, width = x.shape
    if x.dtype != np.float16 or row.dtype != np.int64:
        raise ValueError('The frozen workload requires FP16 features and int64 CSC')
    low, high = 0, n
    while low < high:
        middle = (low + high + 1) // 2
        if (int(row[middle]) + middle + 1) * 8 <= int(adjacency_gib * 2**30):
            low = middle
        else:
            high = middle - 1
    adjacent = (int(row[low]) + low + 1) * 8
    labels = int(y.nbytes)
    available = int(content_gib * 2**30) - adjacent - labels
    if available <= 0:
        raise ValueError('Content budget cannot hold fixed adjacency and labels')
    rows = min(n, available // (2 * width))
    return dict(nodes=int(n), width=int(width), label_bytes=labels,
        adjacency_bytes=adjacent, feature_rows=int(rows),
        feature_gib=rows * 2 * width / 2**30,
        content_budget_gib=content_gib,
        budget_scope='persistent cached values, labels and adjacency; directories/workspaces extra')


def candidate_arm(raw):
    if raw.get('status') != 'complete' or raw.get('source_changed_during_run'):
        raise ValueError('Incomplete or mutated candidate result')
    if not raw.get('config', {}).get('joint_chapters'):
        raise ValueError('The result is not the joint chapter path')
    arms = [a for a in raw['arms'] if a['controller'] == 'ppo-resource']
    if len(arms) != 1 or arms[0].get('status') != 'complete':
        raise ValueError('Exactly one complete primary PPO arm is required')
    return arms[0]


def result_metrics(raw, warmup, candidate=False):
    arm = candidate_arm(raw) if candidate else raw
    if raw.get('status') != 'complete' or raw.get('source_changed_during_run'):
        raise ValueError('Incomplete or mutated result')
    epochs = arm['epochs']
    if not 0 <= warmup < len(epochs):
        raise ValueError('Warmup must leave at least one measured epoch')
    selected = epochs[warmup:]
    seconds = statistics.mean(e['seconds'] for e in selected)
    if seconds <= 0 or not math.isfinite(seconds):
        raise ValueError('Invalid measured time')
    samples = [s for e in selected for s in e.get('resource_samples', []) if s]
    def mean(name):
        vals = [s[name] for s in samples if s.get(name) is not None]
        return statistics.mean(vals) if vals else None
    memory_samples=[s['gpu_used_bytes'] for s in samples if s.get('gpu_used_bytes') is not None]
    return dict(mean_epoch_seconds=seconds, net_seconds=arm['net_seconds'],
        preparation_plus_net_seconds=raw['preparation_seconds'] + arm['net_seconds'],
        gpu_peak_allocated=max(e['gpu_peak_allocated'] for e in selected),
        gpu_peak_reserved=max(e['gpu_peak_reserved'] for e in selected),
        nvml_gpu_used_sampled_peak=max(memory_samples) if memory_samples else None,
        cpu_budget_pct=mean('process_cpu_budget_pct'), gpu_busy_pct=mean('gpu_util_pct'),
        pcie_rx_kb_s=mean('pcie_rx_kb_s'), pcie_tx_kb_s=mean('pcie_tx_kb_s'),
        epochs=len(epochs), measured_epochs=len(selected),
        checkpoint=arm['final_checkpoint'], checkpoint_sha256=arm['final_checkpoint_sha256'])


def verify_work(candidate, baseline):
    arm = candidate_arm(candidate)
    if baseline.get('qualification_only') or baseline.get('config', {}).get('max_batches') or candidate.get('config', {}).get('max_batches'):
        raise ValueError('A diagnostic result cannot enter the full comparison')
    if candidate['weights_sha256'] != baseline['weights_sha256']:
        raise ValueError('Canonical initial weights differ')
    if candidate['dataset_identity'] != baseline['dataset_identity']:
        raise ValueError('Prepared dataset identity differs')
    if len(arm['epochs']) != len(baseline['epochs']):
        raise ValueError('Epoch counts differ')
    for left, right in zip(arm['epochs'], baseline['epochs']):
        for field in ('nodes', 'batches', 'roots_sha256', 'adam_steps', 'cores'):
            if left[field] != right[field]:
                raise ValueError('Work mismatch: epoch %s field %s' % (left['epoch'], field))
    return dict(equal_initial_weights=True, equal_dataset=True, equal_roots_and_steps=True,
        root_order='Native MorphGL mixed execution may reorder; other native/public paths record actual order')


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
