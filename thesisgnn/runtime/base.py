"""Bounded CPU lookahead, independently bounded GPU slots, ordered GPU updates.

CPU sampling and its cold gather happen before a GPU slot is acquired. Training
submits multiple batches and retires their events in order. No task is dropped,
reordered in the optimizer, or resampled when the policy changes.
"""
from collections import deque
from contextlib import nullcontext
import math
import os
import queue
import threading
import time

import dgl
import torch
from dgl.heterograph import DGLBlock
from dgl.heterograph_index import create_unitgraph_from_csr

from thesisgnn.sampling.gpu import GPUSampler
from thesisgnn.runtime.batch import JointFeatures, Slot, Task, BatchPack, event
from thesisgnn.runtime.batch import STATE_NAMES as ORIGINAL_STATE_NAMES
from thesisgnn.runtime.actions import ACTIONS, GPU_ONLY
from thesisgnn.sampling.native import extension
from thesisgnn.supply.routing import cold_fraction
from thesisgnn.runtime.profiles import core_limit

STATE_NAMES = ORIGINAL_STATE_NAMES + ('cpu_ready_tasks', 'gpu_slots_busy',
    'old_generation_tasks', 'pending_cpu_fraction', 'pending_cpu_cold_fraction',
    'epoch_progress','available_cpu_cores') + tuple('pending_action_%d'%i for i in range(len(ACTIONS)))
SERVICE_STATE_NAMES=STATE_NAMES+('cpu_sample_thread_ms','cpu_sample_capacity_ms')


class Runtime:
    def __init__(self, graph, features, monitor=None, batch_size=1024, fanouts=(15,10,5),
                 sample_workers=12, lookahead=16, gpu_slots=3, train_ahead=2, supply='direct',
                 gpu_dispatch='main', cold_allocation='uniform', async_gpu_cold=False, state_contract='observed'):
        if not (1 <= sample_workers <= 12 and 1 <= train_ahead < gpu_slots <= lookahead):
            raise ValueError('Need 1..12 workers and train_ahead < gpu_slots <= lookahead')
        self.features, self.monitor, self.batch_size = features, monitor, batch_size
        self.fanouts = list(fanouts)
        adjacency = graph.adj_tensors if hasattr(graph,'adj_tensors') else graph.adj_sparse
        self.row, self.col, _ = adjacency('csc')
        self.flag = features.cpu_mapping >= 0
        self.native = extension()
        self.supply_kind = supply
        if supply == 'direct':
            from thesisgnn.supply.direct import extension as supply_extension
            self.supply = supply_extension()
        self.gpu = GPUSampler(graph,fanouts,getattr(features,'adj_cache',None))
        self.lookahead, self.train_ahead = lookahead, train_ahead
        self.sample_workers = sample_workers
        self.gpu_dispatch = gpu_dispatch
        self.cold_allocation = cold_allocation
        self.async_gpu_cold = async_gpu_cold
        self.state_contract=state_contract
        self.state_names=SERVICE_STATE_NAMES if state_contract=='service' else STATE_NAMES
        self.priors={}
        if async_gpu_cold and supply!='direct':raise ValueError('Async cold IDs require direct supply')
        self.slots = [Slot(features.raw.shape[1]) for _ in range(gpu_slots)]
        self.free_slots = queue.Queue(gpu_slots)
        for slot in self.slots: self.free_slots.put(slot)
        self.custom_backend = hasattr(dgl.sampling,'sample_neighbors_with_cache')
        if self.custom_backend and gpu_dispatch!='main':
            raise ValueError('Custom DGL 0.9 requires the single launcher/default-stream path')
        # Several legacy custom-DGL transforms still hardcode stream 0 and its
        # workspace pool is not a general cross-stream allocator. Use the same
        # ordered sampling/compute stream as the author executor. CPU sampling
        # and the separate DMA stream remain asynchronous. Official DGL supports
        # the independent preparation-stream variant.
        self.prep = torch.cuda.default_stream() if self.custom_backend else torch.cuda.Stream()
        self.copy = torch.cuda.Stream()
        self.copy_lock = threading.Lock()
        self.cq, self.fq = queue.Queue(lookahead), queue.Queue(gpu_slots)
        self.cv = threading.Condition()
        self.ready, self.inflight, self.host = {}, {}, {}
        self.next_prepare = 0
        self.epoch_serial = 0
        self.generation = 0
        self.error = None
        self.threads = []
        self.helper_tids = {}
        self.available_cpu_cores = 14
        self.stopped = False
        self.ema, self.last_action = {}, GPU_ONLY
        for i in range(sample_workers):
            self._start('sample-%d'%i, lambda i=i:self._sample_worker(i))
        if gpu_dispatch=='thread': self._start('prepare', self._gpu_worker)
        for i in range(2): self._start('gather-%d'%i, lambda i=i:self._gather_worker(i))

    def _start(self, name, function):
        thread = threading.Thread(target=self._guard,args=(function,),name='joint-v2-'+name,daemon=True)
        thread.start(); self.threads.append(thread)

    def _guard(self, function):
        try: function()
        except BaseException as error:
            import traceback
            with self.cv:
                self.error = (error, traceback.format_exc()); self.cv.notify_all()

    @staticmethod
    def _thread(cpus):
        os.sched_setaffinity(0, cpus)
        torch.get_num_threads(); torch.empty(1).add_(1)
        dgl.utils.set_num_threads(1)

    def _sample_worker(self, worker):
        self._thread({worker})
        with self.cv:
            self.helper_tids[worker]=threading.get_native_id();self.cv.notify_all()
        while True:
            task = self.cq.get()
            if task is None: return
            tick, cpu = time.monotonic(), time.thread_time()
            ids, adjs, positions, cold_ids = self.native.sample_supply(task.roots, self.fanouts,
                self.row, self.col, True, True, task.record['sample_seed'], self.flag, 16, 32)
            ids = ids.flatten()
            task.record.update(cpu_sample_ms=(time.monotonic()-tick)*1000,
                cpu_sample_thread_ms=(time.thread_time()-cpu)*1000, cpu_worker=worker)
            n_cpu = int(math.floor(cold_ids.numel()*task.rho+.5))
            tick, cpu = time.monotonic(), time.thread_time()
            # Native gather is serial inside each worker: parallelism is across batches.
            cold = self.native.gather_mlp(self.features.raw,cold_ids[:n_cpu],1,16) if n_cpu else None
            task.record.update(cpu_gather_ms=(time.monotonic()-tick)*1000,
                cpu_gather_thread_ms=(time.thread_time()-cpu)*1000)
            with self.cv:
                self.host[task.index] = (ids, adjs, positions, cold_ids.numel(), cold)
                self.cv.notify_all()

    def _take_prepare(self, block=True):
        with self.cv:
            while not self.stopped:
                task = self.inflight.get(self.next_prepare)
                if task is not None and (task.mode=='gpu' or task.index in self.host):
                    host = self.host.pop(task.index, None)
                    self.next_prepare += 1
                    return task, host
                if not block: return None
                self.cv.wait(.1)
            return None

    def _publish(self, pack):
        with self.cv:
            if pack.index in self.ready: raise RuntimeError('Duplicate batch publication')
            self.ready[pack.index] = pack; self.cv.notify_all()

    def _gpu_worker(self):
        self._thread({14})
        while True:
            item = self._take_prepare()
            if item is None: return
            self._prepare(item)

    def _prepare(self, item):
        # DGL 0.9's custom backend predates automatic PyTorch stream tracking.
        # Both runtimes must point to the same stream; otherwise to_block may
        # consume unfinished sampling output. Official 1.1 handles it itself.
        if hasattr(dgl.sampling,'sample_neighbors_with_cache'):
            from dgl._ffi.streams import stream as dgl_stream
            context = dgl_stream(self.prep)
        else: context = nullcontext()
        with torch.cuda.stream(self.prep), context:
            task, host = item
            task.slot = self.free_slots.get()
            task.refs.append(host)
            if host is None:
                left, right = event(), event(); left.record()
                ids, roots, blocks = self.gpu.sample(task.roots)
                right.record(); task.events['gpu_sample'] = left, right
                cpu_cold = None
            else:
                cpu_ids, adjs, positions, cold_count, cpu_cold = host
                submit_start = time.monotonic()
                with self.copy_lock, torch.cuda.stream(self.copy):
                    left, right = event(), event(); left.record()
                    ids = cpu_ids.cuda(non_blocking=True)
                    roots = task.roots.cuda(non_blocking=True)
                    blocks = []
                    for row, col, _, size in adjs:
                        # create_block() unconditionally infers max GPU IDs,
                        # even when dimensions are supplied. Its item() calls
                        # synchronize every layer. The native sampler already
                        # validates IDs and returns exact dimensions; construct
                        # that known CSC directly, retaining all storage refs.
                        index = create_unitgraph_from_csr(2,size[1],size[0],
                            row.cuda(non_blocking=True),col.cuda(non_blocking=True),
                            torch.empty(0,dtype=torch.int64,device='cuda'),
                            ['coo','csr','csc'],True)
                        block = DGLBlock(index,(['_N'],['_N']),['_E'])
                        block.srcdata[dgl.NID] = ids[:size[1]]
                        block.dstdata[dgl.NID] = ids[:size[0]]
                        blocks.append(block)
                    right.record(); task.events['topology'] = left, right
                task.record['topology_submit_ms'] = (time.monotonic()-submit_start)*1000
                self.prep.wait_event(right)
            if self.supply_kind == 'direct':
                self._direct_supply(task, host, ids, roots, blocks)
                return
            start, end = event(), event(); start.record()
            mapping = self.features.mapping[ids].long()
            hot = (mapping>=0).nonzero().flatten()
            cold = (mapping<0).nonzero().flatten()
            n_cpu = int(math.floor(cold.numel()*task.rho+.5))
            cpu_pos, uva_pos = cold[:n_cpu], cold[n_cpu:]
            x = task.slot.input(ids.numel())
            task.record.update(input_nodes=ids.numel(), sampled_edges=sum(b.num_edges() for b in blocks),
                cold_rows=cold.numel(),cpu_cold_rows=n_cpu,nodes=task.roots.numel())
            metadata_ready = event(); metadata_ready.record()
            if n_cpu:
                id_buffer, host_buffer, stage = task.slot.cold(n_cpu)
                if host is None:
                    selected = ids[cpu_pos]; selected_ready = event(); selected_ready.record()
                    with self.copy_lock, torch.cuda.stream(self.copy):
                        self.copy.wait_event(selected_ready)
                        left, right = event(), event(); left.record()
                        id_buffer.copy_(selected,non_blocking=True); right.record()
                        task.events['id_d2h'] = left, right
                    task.refs.append(selected)
                    id_ready = right
                else:
                    if cold_count != cold.numel() or cpu_cold.shape[0] != n_cpu:
                        raise RuntimeError('CPU/GPU cold plans disagree')
                    host_buffer = cpu_cold
                    id_ready = None
                task.refs.extend([host_buffer,stage,cpu_pos])
            x[hot] = self.features.cached[mapping[hot]].float()
            if uva_pos.numel():
                x[uva_pos] = dgl.utils.gather_pinned_tensor_rows(self.features.raw,ids[uva_pos]).float()
            y = self.features.labels[roots]; end.record()
            task.events['gpu_supply'] = start, end
            task.refs.extend([ids,roots,blocks,mapping,hot,cold])
            pack = BatchPack(task.index,blocks,x,y,end,task,ids)
            if n_cpu:
                args = (pack,id_buffer,id_ready,host_buffer,stage,cpu_pos,metadata_ready)
                if host is None: self.fq.put(args)
                else: self._finish_cold(args)
            else: self._publish(pack)


    def _direct_supply(self, task, host, ids, roots, blocks):
        if host is None and task.rho and self.async_gpu_cold:
            self._async_cold_supply(task,ids,roots,blocks)
            return
        start, end = event(), event(); start.record()
        if host is not None:
            cpu_ids, adjs, positions, n_cold, cpu_cold = host
            plan = positions[:-1].cuda(non_blocking=True) if task.rho else torch.empty(0,dtype=torch.int64,device='cuda')
        elif task.rho:
            mask = self.features.mapping[ids] < 0
            ranks = mask.cumsum(0)
            n_cold = int(ranks[-1].item())
            plan = torch.where(mask,ranks-1,-1)
            task.refs.extend([mask,ranks])
        else:
            # Statistics are resolved after the completion event; there is no
            # host synchronization on this pure UVA supply path.
            task.cold_counter = (self.features.mapping[ids]<0).sum()
            n_cold = 0
            plan = torch.empty(0,dtype=torch.int64,device='cuda')
        n_cpu = int(math.floor(n_cold*task.rho+.5))
        x = task.slot.input(ids.numel())
        task.record.update(input_nodes=ids.numel(),sampled_edges=sum(b.num_edges() for b in blocks),
            cold_rows=n_cold,cpu_cold_rows=n_cpu,nodes=task.roots.numel())
        if n_cpu:
            id_buffer, host_buffer, stage = task.slot.cold(n_cpu)
            if host is None:
                selected = torch.empty(n_cpu,dtype=torch.int64,device='cuda')
                self.supply.compact(ids,plan,n_cpu,selected)
                metadata_ready = event(); metadata_ready.record()
                with self.copy_lock, torch.cuda.stream(self.copy):
                    self.copy.wait_event(metadata_ready)
                    left, right = event(), event(); left.record()
                    id_buffer.copy_(selected,non_blocking=True); right.record()
                    task.events['id_d2h'] = left, right
                task.refs.append(selected); id_ready = right
            else:
                host_buffer, id_ready = cpu_cold, None
                metadata_ready = event(); metadata_ready.record()
            task.refs.extend([host_buffer,stage])
        self.supply.fetch(ids,self.features.mapping,self.features.raw,self.features.cached,plan,n_cpu,x)
        y = self.features.labels[roots]; end.record()
        task.events['gpu_supply'] = start, end
        task.refs.extend([ids,roots,blocks,plan])
        pack = BatchPack(task.index,blocks,x,y,end,task,ids)
        if n_cpu:
            args = pack,id_buffer,id_ready,host_buffer,stage,plan,metadata_ready
            if host is None: self.fq.put(args)
            else: self._finish_cold(args)
        else: self._publish(pack)

    def _async_cold_supply(self,task,ids,roots,blocks):
        start,end=event(),event();start.record()
        mask=self.features.mapping[ids]<0
        ranks=mask.cumsum(0);total=ranks[-1:];plan=torch.where(mask,ranks-1,-1)
        task.cold_counter=total[0]
        x=task.slot.input(ids.numel());n=ids.numel()+1
        # A separate metadata buffer avoids allocating a worst-case feature
        # matrix. It is safe to reuse only after this slot's training retires.
        if getattr(task.slot,'async_id_capacity',0)<n:
            task.slot.async_id_capacity=((n+8191)//8192)*8192
            task.slot.async_ids=torch.empty(task.slot.async_id_capacity,dtype=torch.int64,pin_memory=True)
        host_ids=task.slot.async_ids[:n]
        selected=torch.zeros(n,dtype=torch.int64,device='cuda')
        self.supply.compact_async(ids,plan,total,task.rho,selected)
        metadata_ready=event();metadata_ready.record()
        with self.copy_lock,torch.cuda.stream(self.copy):
            self.copy.wait_event(metadata_ready)
            left,right=event(),event();left.record()
            host_ids.copy_(selected,non_blocking=True);right.record()
        task.events['id_d2h']=left,right
        task.record.update(input_nodes=ids.numel(),sampled_edges=sum(b.num_edges() for b in blocks),
            cold_rows=0,cpu_cold_rows=0,nodes=task.roots.numel(),async_gpu_cold=True,
            id_d2h_bytes=n*8)
        self.supply.fetch_async(ids,self.features.mapping,self.features.raw,self.features.cached,plan,total,task.rho,x)
        y=self.features.labels[roots];end.record();task.events['gpu_supply']=start,end
        task.refs.extend([ids,roots,blocks,mask,ranks,total,plan,selected,host_ids])
        pack=BatchPack(task.index,blocks,x,y,end,task,ids)
        self.fq.put((pack,host_ids,right,None,None,plan,metadata_ready))

    def _finish_cold(self, item):
        pack, ids, id_ready, host, stage, positions, metadata_ready = item
        with self.copy_lock, torch.cuda.stream(self.copy):
            self.copy.wait_event(metadata_ready)
            left, right = event(), event(); left.record()
            stage.copy_(host,non_blocking=True)
            if self.supply_kind == 'direct': self.supply.scatter(positions,host.shape[0],stage,pack.x)
            else: pack.x[positions] = stage.float()
            right.record(); pack.task.events['cold_h2d'] = left, right
            self.copy.wait_event(pack.ready)
            pack.ready = event(); pack.ready.record()
        self._publish(pack)

    def _gather_worker(self, worker):
        self._thread({12+worker})
        with self.cv:
            self.helper_tids[12+worker]=threading.get_native_id();self.cv.notify_all()
        while True:
            item = self.fq.get()
            if item is None: return
            pack, ids, id_ready, host, stage, positions, metadata_ready = item
            tick = time.monotonic(); id_ready.synchronize()
            pack.task.record['id_ready_wait_ms'] = (time.monotonic()-tick)*1000
            if pack.task.record.get('async_gpu_cold'):
                n_cpu=int(ids[0])
                if not 0<=n_cpu<ids.numel():raise RuntimeError('Invalid asynchronous cold count')
                pack.task.record['cpu_cold_rows']=n_cpu
                if n_cpu==0:
                    self._publish(pack)
                    continue
                ids=ids[1:n_cpu+1]
                _,host,stage=pack.task.slot.cold(n_cpu)
                pack.task.refs.extend([host,stage])
                item=(pack,ids,id_ready,host,stage,positions,metadata_ready)
            tick, cpu = time.monotonic(), time.thread_time()
            self.native.gather_into(self.features.raw,ids,host,1,16)
            pack.task.record.update(cpu_gather_ms=(time.monotonic()-tick)*1000,
                cpu_gather_thread_ms=(time.thread_time()-cpu)*1000)
            self._finish_cold(item)

    def _dispatch(self, index, roots, action, generation, epoch):
        alpha, target_rho = ACTIONS[action]
        self.quota += alpha
        mode = 'gpu' if self.quota>=1 else 'cpu'
        if mode=='gpu': self.quota -= 1
        rho = cold_fraction(alpha,target_rho,mode,self.cold_allocation)
        task = Task(index,None,roots,action,generation,mode,rho,record=dict(batch=index,
            action=action,generation=generation,mode=mode,rho=rho,target_rho=target_rho,
            sample_seed=(5489+epoch*104729+index)%2**32,dispatch_monotonic=time.monotonic()))
        with self.cv:
            self.inflight[index] = task; self.cv.notify_all()
        if mode=='cpu': self.cq.put(task)

    def _get(self, index):
        deadline = time.monotonic()+300
        while True:
            with self.cv:
                if index in self.ready: return self.ready.pop(index)
                if self.error: raise RuntimeError(self.error[1]) from self.error[0]
            if time.monotonic()>deadline: raise TimeoutError('Preparing batch %d'%index)
            if self.gpu_dispatch=='main' and not self.free_slots.empty():
                item = self._take_prepare(block=False)
                if item is not None:
                    self._prepare(item)
                    continue
            with self.cv: self.cv.wait(.001)

    def calibrate_services(self,runs):
        # Use measured service counters, not the grid's winning-action labels.
        # Startup/warm batches are excluded. Missing routes cannot be inferred.
        priors={}
        endpoints={run['action']:run for run in runs}
        for action,keys in ((0,('cpu_sample_ms','cpu_sample_thread_ms')),
                            (2,('cpu_gather_ms','cpu_gather_thread_ms')),
                            (12,('gpu_sample_ms','gpu_supply_ms','train_ms'))):
            if action not in endpoints:raise ValueError('Service calibration needs fixed actions 0, 2, 12')
            records=endpoints[action]['records'][32:]
            for key in keys:
                values=[r[key] for r in records if key in r]
                if values:priors[key]=sum(values)/len(values)
        self.priors=priors
        return priors

    def observation(self, previous, records):
        keys=STATE_NAMES[:14]+(('cpu_sample_thread_ms',) if self.state_contract=='service' else ())
        for key in keys:
            values = [r[key] for r in records if key in r]
            if values:
                value = sum(values)/len(values)
                self.ema[key] = .5*self.ema.get(key,value)+.5*value
        with self.cv:
            inflight = list(self.inflight.values())
            measured=dict(self.priors,**self.ema)
            values = dict(measured,ready_tasks=len(self.ready),inflight_tasks=len(inflight),
                inflight_cpu=sum(t.mode=='cpu' for t in inflight),inflight_gpu=sum(t.mode=='gpu' for t in inflight),
                old_action_tasks=sum(t.action!=previous for t in inflight),
                old_generation_tasks=sum(t.generation<self.generation for t in inflight),
                cpu_ready_tasks=len(self.host),gpu_slots_busy=len(self.slots)-self.free_slots.qsize(),
                pending_cpu_fraction=sum(t.mode=='cpu' for t in inflight)/max(1,len(inflight)),
                pending_cpu_cold_fraction=sum(t.rho for t in inflight)/max(1,len(inflight)))
            values.update({'pending_action_%d'%i:sum(t.action==i for t in inflight)/max(1,len(inflight))
                for i in range(len(ACTIONS))})
        values['epoch_progress']=(records[-1]['batch']+1)/self.epoch_batches if records else 0.
        values['available_cpu_cores']=self.available_cpu_cores/14
        if self.state_contract=='service':
            values['cpu_sample_capacity_ms']=values.get('cpu_sample_thread_ms',0)/min(self.sample_workers,self.available_cpu_cores)
        values.update(previous_alpha=ACTIONS[previous][0],previous_rho=ACTIONS[previous][1])
        hardware = self.monitor.read() if self.monitor else None
        free,total = (hardware['gpu_free_bytes'],hardware['gpu_total_bytes']) if hardware else torch.cuda.mem_get_info()
        values.update(cpu_util=(hardware.get('process_cpu_budget_pct') or 0)/100 if hardware else 0,
            gpu_util=hardware['gpu_util_pct']/100 if hardware else 0,
            gpu_free_fraction=free/total,gpu_reserved_fraction=torch.cuda.memory_reserved()/total)
        scales = {name:100 for name in STATE_NAMES[:10]}
        scales.update(cpu_sample_thread_ms=100,cpu_sample_capacity_ms=100)
        scales.update(input_nodes=1e6,sampled_edges=1e6,cold_rows=1e6,cpu_cold_rows=1e6,
            ready_tasks=len(self.slots),inflight_tasks=self.lookahead,inflight_cpu=self.lookahead,
            inflight_gpu=self.lookahead,old_action_tasks=self.lookahead,old_generation_tasks=self.lookahead,
            cpu_ready_tasks=self.lookahead,gpu_slots_busy=len(self.slots))
        return [min(10.,max(0.,values.get(name,0)/scales.get(name,1))) for name in self.state_names],dict(values=values,hardware=hardware)

    def _set_cores(self, limit):
        with self.cv:
            deadline=time.monotonic()+10
            while len(self.helper_tids)<self.sample_workers+2:
                if self.error:raise RuntimeError(self.error[1]) from self.error[0]
                if time.monotonic()>deadline:raise TimeoutError('Worker initialization')
                self.cv.wait(.01)
            for logical,tid in self.helper_tids.items():os.sched_setaffinity(tid,{logical%limit})
        self.available_cpu_cores=limit

    def _train(self, pack, model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        output = model(pack.blocks, pack.x)
        loss = torch.nn.functional.cross_entropy(output, pack.y)
        loss.backward()
        optimizer.step()
        return output, loss

    def run_epoch(self,model,optimizer,roots,epoch,choose,reference,window=32,validate=None,resource_profile='steady'):
        if self.inflight or self.ready or self.host: raise RuntimeError('Previous epoch not retired')
        batches = list(roots.split(self.batch_size))
        self.epoch_batches = len(batches)
        if not batches: raise ValueError('Empty epoch')
        with self.cv: self.next_prepare = 0
        self.quota, self.generation = .5, 0
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        start, cpu_start = time.monotonic(),time.process_time(); window_start = start
        self._set_cores(core_limit(resource_profile,0,epoch))
        records, windows, window_rows, pending = [],[],[],deque()
        control_start = time.monotonic()
        state, observation = self.observation(self.last_action,[])
        action, policy = choose(state); self.last_action = action
        control_ms = (time.monotonic()-control_start)*1000
        dispatched = 0
        def fill():
            nonlocal dispatched
            while dispatched<len(batches) and len(self.inflight)<self.lookahead:
                self._dispatch(dispatched,batches[dispatched],action,self.generation,epoch)
                dispatched += 1
        fill()
        train_stream = torch.cuda.current_stream()
        def retire():
            nonlocal window_start, state, observation, action, policy, control_ms, window_rows
            pack, output, loss, before, left, right = pending.popleft()
            right.synchronize()
            record = pack.task.record
            record['available_cpu_cores_at_retirement']=self.available_cpu_cores
            if hasattr(pack.task,'cold_counter'): record['cold_rows'] = int(pack.task.cold_counter)
            record.update(loss=float(loss.detach()),train_ms=left.elapsed_time(right),
                device_input_wait_ms=before.elapsed_time(left),completed_monotonic=time.monotonic())
            for name,(a,b) in pack.task.events.items(): record[name+'_ms'] = a.elapsed_time(b)
            if not math.isfinite(record['loss']): raise RuntimeError('Nonfinite loss')
            with self.cv: del self.inflight[pack.index]
            records.append(record); window_rows.append(record)
            # Lifetime: both CPU pinned buffers and all cross-stream GPU tensors live
            # until training completion; slot reuse is permitted only at this point.
            self.free_slots.put(pack.task.slot)
            if len(window_rows)==window or len(records)==len(batches):
                end = time.monotonic(); duration = end-window_start
                windows.append(dict(state=state,observation=observation,action=action,policy=policy,
                    reward=-duration/len(window_rows)/reference,seconds=duration,
                    observation_and_inference_ms=control_ms,completed=len(window_rows),
                    first_batch=records[-1]['batch']-len(window_rows)+1,last_batch=records[-1]['batch'],
                    actual_actions=[r['action'] for r in window_rows]))
                self.ema['last_batch_seconds'] = duration/len(window_rows)
                if len(records)<len(batches):
                    window_start = end; control_start = time.monotonic()
                    limit=core_limit(resource_profile,len(records),epoch)
                    if limit!=self.available_cpu_cores:self._set_cores(limit)
                    self.generation += 1
                    state, observation = self.observation(action,window_rows)
                    action, policy = choose(state); self.last_action = action
                    control_ms = (time.monotonic()-control_start)*1000
                window_rows = []
            fill()
        for index in range(len(batches)):
            if len(pending)>=self.train_ahead: retire()
            tick = time.monotonic(); pack = self._get(index)
            pack.task.record['host_input_wait_ms'] = (time.monotonic()-tick)*1000
            before,left,right = event(),event(),event(); before.record()
            train_stream.wait_event(pack.ready); left.record()
            if validate is not None: validate(pack)
            submit_start = time.monotonic()
            output, loss = self._train(pack, model, optimizer)
            right.record()
            pack.task.record['train_submit_ms'] = (time.monotonic()-submit_start)*1000
            pending.append((pack,output,loss,before,left,right))
            # A decision describes 32 actually completed updates. Preparation keeps
            # running and every previously dispatched task retains its old action.
            if (index+1)%window==0 or index+1==len(batches):
                while pending: retire()
        end = time.monotonic()
        assert not self.inflight and not self.ready and not self.host
        assert self.free_slots.qsize()==len(self.slots)
        assert [r['batch'] for r in records]==list(range(len(batches)))
        assert sum(r['nodes'] for r in records)==roots.numel()
        return dict(epoch=epoch,warmup=epoch==0,seconds=end-start,records=records,windows=windows,
            resource_profile=resource_profile,
            start_monotonic=start,end_monotonic=end,cpu_seconds=time.process_time()-cpu_start,
            batches=len(records),nodes=roots.numel(),losses=[r['loss'] for r in records],
            observation_and_inference_ms=sum(w['observation_and_inference_ms'] for w in windows),
            gpu_peak_allocated=torch.cuda.max_memory_allocated(),gpu_peak_reserved=torch.cuda.max_memory_reserved())

    def close(self):
        if self.stopped: return
        with self.cv: self.stopped = True; self.cv.notify_all()
        for _ in range(self.sample_workers): self.cq.put(None,timeout=10)
        for _ in range(2): self.fq.put(None,timeout=10)
        for thread in self.threads:
            thread.join(timeout=30)
            if thread.is_alive(): raise RuntimeError('Worker did not terminate: '+thread.name)
        torch.cuda.synchronize()
