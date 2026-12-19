"""Original MorphGL planner/executor and bundled DUCATI, matched to joint runs.

No fixed schedule or replacement sampler is used. Native mixed partitions are
aligned to whole CPU batches so their optimizer step count matches all peers;
the final partial batch stays on GPU. The adjustment is recorded, not hidden.
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from thesisgnn.utils.common import before_import, save, seed, make_model, roots_for, source_hashes, tensor_sha, sha
from thesisgnn.utils.platform import cpu_ids
from thesisgnn.utils.resource_lock import exclusive_resources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('morphgl', 'ducati'), required=True)
    parser.add_argument('--dataset', choices=('uk', 'twitter', 'ogbn-papers100M'), required=True)
    parser.add_argument('--model', choices=('sage', 'gcn', 'gat'), required=True)
    parser.add_argument('--fanouts', nargs=3, type=int, default=[15,10,5],
                        help='Three fanouts in root-to-outer-hop order')
    parser.add_argument('--workspace-root', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache-gib', type=float, default=15.)
    parser.add_argument('--root-seed', type=int, default=160001)
    parser.add_argument('--max-batches', type=int, default=0)
    parser.add_argument('--cpu-queue', type=int, default=48)
    parser.add_argument('--gpu-buffer-size', type=int, default=None,
        help='Explicit author GPU buffer size; paper/released entry uses 10. Omit to replay legacy GCN=2/others=10 protocol.')
    parser.add_argument('--qualification-cache-split', action='store_true',
        help='Diagnostic only: explicit 50/50 cache split for tiny-graph API checks')
    args = parser.parse_args()
    if any(k<1 for k in args.fanouts):parser.error('Three positive root-to-outer fanouts are required')
    if args.out.exists():
        parser.error('Output exists; keep the old run')
    trace_bytes = args.trace.read_bytes()
    phases = json.loads(trace_bytes)['phases']
    if not phases or any(p['cores'] != 14 or p['feature_gib'] != args.cache_gib for p in phases):
        parser.error('Original native baselines here use the fixed 14-core/content-budget protocol')
    if args.cache_gib <= 0 or args.max_batches < 0 or args.cpu_queue < 1 or (args.gpu_buffer_size is not None and args.gpu_buffer_size<1):
        parser.error('Invalid cache, queue or batch limit')
    if args.qualification_cache_split and not args.max_batches:
        parser.error('Diagnostic cache split requires an explicit bounded batch limit')
    before_import()
    from thesisgnn.utils.ffi import install
    install()
    output = dict(status='waiting', pid=os.getpid(),
        config={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        trace=json.loads(trace_bytes), trace_sha256=hashlib.sha256(trace_bytes).hexdigest(), epochs=[])
    output['fanout_contract']='Config is root-to-outer order; author DUCATI receives reversed layer-order fanouts, author CPU FastSampler receives root-to-outer fanouts.'
    save(args.out, output)
    data = monitor = collector = trainer = cpu = gpu = inputs = None
    stop = threading.Event()
    samples, errors = [], []
    with exclusive_resources('joint-native-' + args.method + '-' + args.dataset + '-' + args.model):
        try:
            import numpy as np
            import torch
            import dgl
            from thesisgnn.data.dataset import Dataset
            from thesisgnn.data.registration import pin_graph_readonly
            from thesisgnn.utils.monitor import Monitor
            from thesisgnn.utils.common import release_file_cache
            from experiments.external_trace import helper_affinity
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            seed(0)
            if not hasattr(dgl.sampling, 'sample_neighbors_with_cache'):
                raise RuntimeError('Native MorphGL/DUCATI requires its custom DGL environment')
            started = time.monotonic()
            workspace = args.workspace_root.resolve()
            original = workspace / 'baselines/MorphGL'
            # readonly_graph is the original baseline registration adapter only.
            sys.path[:0] = [str(original), str(workspace / 'src')]
            import MorphGL
            from MorphGL.iterators import prepare_salient, prepare_ducati
            from MorphGL.pinned_data import configure_readonly_registration
            configure_readonly_registration(True)
            external = [p for p in original.rglob('*') if p.is_file()
                and p.suffix in ('.py', '.cpp', '.cu', '.h', '.hpp')
                and not {'.ipynb_checkpoints', '__pycache__'}.intersection(p.parts)]
            external.append(workspace / 'src/readonly_graph.py')
            external_hashes = {str(p.relative_to(workspace)):sha(p) for p in external}
            hashes = source_hashes()
            release_file_cache(args.dataset)
            data = Dataset(args.dataset)
            data.prefault()
            data.owners.append(pin_graph_readonly(data.graph))
            model, weights = make_model(args.model, data.width, data.classes, args.dataset)
            counts = tuple(torch.from_numpy(np.load(data.path / (name + '.npy'), mmap_mode='r'))
                for name in ('adj_counts', 'nfeat_counts'))
            output.update(source_sha256=hashes, external_source_sha256=external_hashes,
                weights_sha256=sha(weights), dataset_identity=data.identity(),
                preparation_seconds=time.monotonic() - started, device=torch.cuda.get_device_name(),
                software=dict(torch=torch.__version__, dgl=dgl.__version__))
            save(args.out, output)
            monitor = Monitor(os.getpid(), 16)
            def collect():
                try:
                    while not stop.is_set():
                        samples.append(monitor.read())
                        stop.wait(.1)
                except BaseException:
                    errors.append(traceback.format_exc())
            collector = threading.Thread(target=collect, daemon=True)
            collector.start()
            init_start = time.monotonic()
            optimizer = torch.optim.Adam(model.parameters(), lr=.003)
            initial = copy.deepcopy(model.state_dict())
            initial_opt = copy.deepcopy(optimizer.state_dict())
            roots = roots_for(data, args.root_seed, args.max_batches)
            # Both native cache allocation and the complete MorphGL profiling
            # cost are in init/net. The author's dual-cache allocator is active.
            budgets=(args.cache_gib,args.cache_gib/2,args.cache_gib/2) if args.qualification_cache_split else (args.cache_gib,-1,-1)
            gpu = prepare_ducati(data.graph, (data.x, data.y.unsqueeze(-1)), list(reversed(args.fanouts)),
                roots.cuda(), 1024, counts, budgets)
            native_cpu = prepare_salient(data.x, data.y.unsqueeze(-1), data.row, data.col,
                roots if args.method == 'morphgl' else torch.empty(0, dtype=torch.int64),
                1024, 14, list(args.fanouts))
            if hasattr(native_cpu, 'max_items_in_queue'):
                native_cpu.max_items_in_queue = min(args.cpu_queue, len(native_cpu))
            sampler_tids = set()
            class AuditedCPU:
                def __getattr__(self, name):
                    return getattr(native_cpu, name)
                @property
                def idx(self):
                    return native_cpu.idx
                @idx.setter
                def idx(self, value):
                    native_cpu.idx = value
                def __len__(self):
                    return len(native_cpu)
                def __iter__(self):
                    before = set(map(int, os.listdir('/proc/self/task')))
                    os.sched_setaffinity(0, set(cpu_ids()[:14]))
                    try:
                        iterator = iter(native_cpu)
                    finally:
                        os.sched_setaffinity(0, {cpu_ids()[15]})
                    sampler_tids.update(set(map(int, os.listdir('/proc/self/task'))) - before)
                    helper_affinity(14, sampler_tids=sampler_tids)
                    return iterator
            cpu = AuditedCPU() if args.method == 'morphgl' else native_cpu
            loss_fn = torch.nn.CrossEntropyLoss()
            inputs = dict(GPU_id=0, CPU_cores=14, CPU_loader=cpu, GPU_loader=gpu,
                dataset=(data.x, data.y.unsqueeze(-1), data.row, data.col, data.graph, roots, data.classes),
                model=(model, loss_fn, optimizer))
            cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
            if args.method == 'morphgl':
                helper_affinity(14, sampler_tids=sampler_tids)
                MorphGL.Profiler(1, inputs)
                previous = feedback = None
                for _ in range(10000):
                    previous = MorphGL.Partitioner(previous, feedback)
                    buffer_size=args.gpu_buffer_size if args.gpu_buffer_size is not None else (2 if args.model=='gcn' else 10)
                    feedback, plan, converged = MorphGL.Scheduler(previous,buffer_size)
                    if converged:
                        break
                else:
                    raise RuntimeError('Author scheduler did not converge')
            else:
                plan = ('no_pipe', 0, 0)
            model.load_state_dict(initial)
            optimizer.load_state_dict(initial_opt)
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state_all(gpu_rng)
            trainer = MorphGL.Executor(inputs, plan)
            cache_values = sum(t.numel()*t.element_size() for t in gpu.all_cache)
            cache_adj = sum(t.numel()*t.element_size() for t in
                (gpu.sampler.cached_indptr, gpu.sampler.cached_indices))
            if cache_values + cache_adj > int(args.cache_gib*2**30) + 4096:
                raise RuntimeError('Native cached values exceed the declared content budget')
            output.update(status='running', init_seconds=time.monotonic()-init_start,
                qualification_only=args.qualification_cache_split,
                baseline_scope='Original MorphGL Profiler/Partitioner/Scheduler/Executor' if args.method=='morphgl'
                    else 'Original bundled DUCATI dual-cache allocator and GPU sampler via no_pipe',
                planner=dict(schedule=plan, profile=MorphGL.prof_infos,
                    model_optimizer_rng_restored=True, fixed_schedule=False,
                    requested_gpu_buffer_size=args.gpu_buffer_size,
                    effective_gpu_buffer_size=2 if args.gpu_buffer_size is None and args.model=='gcn' else (args.gpu_buffer_size or 10),
                    cpu_queue=args.cpu_queue),
                cached_content=dict(feature_label_bytes=cache_values, adjacency_bytes=cache_adj),
                timing_contract='All epochs useful; first epoch omitted only from steady summary. Net includes native cache allocation and profiling. Common dataset/model preparation separate.',
                partition_contract='Author split rounded down to full CPU batches; preserves membership and equal Adam count, may change order')
            save(args.out, output)
            seed(0)
            original_batch = trainer.train_one_batch
            epoch_stats = {}
            def counted(batch, event=None):
                epoch_stats['nodes'] += int(batch[1]) if len(batch)==5 else int(batch[1].numel())
                epoch_stats['batches'] += 1
                return original_batch(batch, event)
            trainer.train_one_batch = counted
            losses = []
            def recorded_loss(prediction, target):
                loss = loss_fn(prediction, target)
                losses.append(loss.detach())
                return loss
            trainer.loss_fn = recorded_loss
            from loaders import partition_train_idx
            for epoch, phase in enumerate(phases):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                roots = roots_for(data, args.root_seed+epoch*7919, args.max_batches)
                boundary = None
                raw_cpu_nodes = None
                if plan[0] == 'ada_pipe':
                    raw_cpu, raw_gpu = partition_train_idx(roots, plan[1]/(plan[1]+plan[2]))
                    ordered = torch.cat((raw_cpu, raw_gpu.cpu()))
                    raw_cpu_nodes = raw_cpu.numel()
                    boundary = (raw_cpu.numel()//1024)*1024
                    trainer.cpu_loader.idx = ordered[:boundary]
                    trainer.gpu_loader.idx = ordered[boundary:]
                    assert torch.equal(ordered.sort().values, roots.sort().values)
                elif plan[0] == 'naive_pipe':
                    trainer.cpu_loader.idx = roots
                else:
                    trainer.gpu_loader.idx = roots
                helpers = helper_affinity(14, sampler_tids=sampler_tids)
                epoch_stats = dict(nodes=0, batches=0)
                losses.clear()
                trainer.train_one_epoch()
                torch.cuda.synchronize()
                end = time.monotonic()
                expected = math.ceil(roots.numel()/1024)
                assert epoch_stats == dict(nodes=roots.numel(), batches=expected)
                adam = sorted({int(state['step']) for state in optimizer.state.values()})
                assert adam == [(epoch+1)*expected]
                values = torch.stack(losses).cpu()
                assert values.numel()==expected and torch.isfinite(values).all()
                row = dict(epoch=epoch, cores=14, feature_gib=phase['feature_gib'],
                    seconds=end-start, start_monotonic=start, end_monotonic=end,
                    nodes=epoch_stats['nodes'], batches=expected, roots_sha256=tensor_sha(roots),
                    adam_steps=adam, root_membership_verified=True,
                    root_order_preserved=plan[0]!='ada_pipe', aligned_cpu_nodes=boundary,
                    author_cpu_nodes=raw_cpu_nodes,
                    alignment_moved_to_gpu=0 if boundary is None else raw_cpu_nodes-boundary,
                    helper_affinity=helpers, mean_loss=float(values.mean()),
                    gpu_peak_allocated=torch.cuda.max_memory_allocated(),
                    gpu_peak_reserved=torch.cuda.max_memory_reserved(),
                    resource_samples=[s for s in samples if s and start<=s['monotonic']<=end])
                output['epochs'].append(row)
                save(args.out, output)
                print(json.dumps({k:row[k] for k in ('epoch','seconds','nodes','batches')}), flush=True)
            checkpoint = args.out.with_suffix('.pt')
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()}, checkpoint)
            assert all(sha(workspace/name)==value for name,value in external_hashes.items())
            if errors:
                raise RuntimeError(errors[0])
            output.update(status='complete', net_seconds=output['init_seconds']+sum(e['seconds'] for e in output['epochs']),
                final_checkpoint=str(checkpoint.resolve()), final_checkpoint_sha256=sha(checkpoint),
                source_changed_during_run=hashes!=source_hashes())
            save(args.out, output)
        except BaseException:
            output.update(status='failed', error=traceback.format_exc())
            save(args.out, output)
            raise
        finally:
            stop.set()
            if collector is not None:
                collector.join(timeout=5)
            if monitor is not None:
                monitor.close()
            trainer = cpu = gpu = inputs = None
            gc.collect()
            if data is not None:
                data.close()


if __name__ == '__main__':
    main()
