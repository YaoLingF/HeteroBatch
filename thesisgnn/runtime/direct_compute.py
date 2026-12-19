"""Raw-cache/DMA/UVA first aggregation using the ordinary ordered BatchPack."""
import math
import torch
from thesisgnn.runtime.batch import BatchPack, event
from thesisgnn.compute.direct import DirectInputs, Preaggregated


def prepare(rt, task, host, ids, roots, blocks):
    start, end = event(), event()
    start.record()
    if host is not None:
        _, _, positions, n_cold, cpu_cold = host
        plan = positions[:-1].cuda(non_blocking=True)
    elif task.rho:
        mask = rt.features.mapping[ids] < 0
        ranks = mask.cumsum(0)
        n_cold = int(ranks[-1])
        plan = torch.where(mask, ranks-1, -1)
        task.refs.extend([mask, ranks])
    else:
        task.cold_counter = (rt.features.mapping[ids]<0).sum()
        n_cold = 0
        plan = torch.empty(0, dtype=torch.int64, device='cuda')
    n_cpu = int(math.floor(n_cold*task.rho+.5))
    stage = torch.empty((0, rt.features.raw.shape[1]), dtype=torch.float16, device='cuda')
    if n_cpu:
        id_buffer, host_buffer, stage = task.slot.cold(n_cpu)
        if host is None:
            selected = torch.empty(n_cpu, dtype=torch.int64, device='cuda')
            rt.supply.compact(ids, plan, n_cpu, selected)
            metadata_ready = event(); metadata_ready.record()
            with rt.copy_lock, torch.cuda.stream(rt.copy):
                rt.copy.wait_event(metadata_ready)
                left, right = event(), event(); left.record()
                id_buffer.copy_(selected, non_blocking=True); right.record()
            task.events['id_d2h'] = left, right
            task.refs.append(selected)
            id_ready = right
        else:
            host_buffer, id_ready = cpu_cold, None
            metadata_ready = event(); metadata_ready.record()
        task.refs.extend([host_buffer, stage])
    task.record.update(input_nodes=ids.numel(), sampled_edges=sum(b.num_edges() for b in blocks),
        cold_rows=n_cold, cpu_cold_rows=n_cpu, nodes=task.roots.numel(), direct_first_layer=True)
    y = rt.features.labels[roots]
    end.record(); task.events['gpu_supply'] = start, end
    task.refs.extend([ids, roots, blocks, plan, stage])
    pack = BatchPack(task.index, blocks, DirectInputs(plan, stage, n_cpu), y, end, task, ids)
    if n_cpu:
        item = pack, id_buffer, id_ready, host_buffer, stage, plan, metadata_ready
        if host is None:
            rt.fq.put(item)
        else:
            rt._finish_cold(item)
    else:
        rt._publish(pack)


def finish(rt, item):
    pack, ids, id_ready, host, stage, plan, metadata_ready = item
    with rt.copy_lock, torch.cuda.stream(rt.copy):
        rt.copy.wait_event(metadata_ready)
        left, right = event(), event(); left.record()
        stage.copy_(host, non_blocking=True)
        right.record(); pack.task.events['cold_h2d'] = left, right
        rt.copy.wait_event(pack.ready)
        pack.ready = event(); pack.ready.record()
    rt._publish(pack)


def aggregate(rt, pack):
    # Experimental runtimes move only this custom kernel. Graph creation,
    # format access and all legacy DGL operations stay on the original stream.
    stream = getattr(rt, 'aggregate_stream', None) or rt.prep
    with torch.cuda.stream(stream):
        stream.wait_event(pack.ready)
        left, right = event(), event(); left.record()
        g = pack.blocks[0]._thesis_graph
        x = pack.x
        locations = torch.empty(0, dtype=torch.int32, device='cuda')
        if rt.device_cache is not None:
            cache = rt.device_cache
            stats = torch.zeros(3, dtype=torch.int32, device='cuda')
            pack.task.device_cache_stats = stats
            cache.statistics.append((pack.task.record, stats))
            locations = cache.ops.resolve(pack.ids, rt.features.mapping, x.plan, x.n_cpu,
                cache.tags, cache.ages, rt.features.static_rows, pack.index, pack.task.mode=='cpu', stats)
            pack.task.direct_source = x
            pack.task.refs.append(locations)
        a, s = rt.direct_ops.direct(pack.ids, rt.features.mapping, locations, x.plan, rt.features.cached,
            x.stage, rt.features.raw, x.n_cpu, g['row'], g['col'], g['source_norm'],
            g['target_norm'], rt.model_kind=='gcn')
        pack.x = Preaggregated(a, s)
        right.record(); pack.ready = right
        pack.task.events['direct_aggregate'] = left, right
        if hasattr(rt, 'stage_mode'):
            pack.task.record.update(aggregate_stream=int(stream.cuda_stream),
                aggregate_stream_is_auxiliary=stream != rt.prep)
        pack.task.record['materialized_input_bytes'] = (a.numel()+s.numel())*4
