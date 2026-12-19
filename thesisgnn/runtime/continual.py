"""Train every root once, with cooperative stop-admission/drain boundaries.

No CUDA kernel or CPU sampling worker is killed. A deadline stops admission;
already dispatched work finishes and remains committed optimizer work. The
caller resumes from the returned root count. Deadline overshoot is measured.
"""
from collections import deque
import math
import time
import torch
from thesisgnn.runtime.cooperative import Runtime as Cooperative
from thesisgnn.runtime.batch import event


class Runtime(Cooperative):
    def segment(self,model,optimizer,roots,epoch,offset,configuration,cores,
                deadline_seconds=None,probe=False,guard_rate=None,deadline_after_batches=0):
        if self.inflight or self.ready or self.host:
            raise RuntimeError('Segment boundary is not drained')
        start=time.monotonic();cpu_start=time.process_time()
        self.batch_offset=offset
        self.prepared_indices.clear();self.next_prepare=0
        self.quota,self.generation=.5,0
        self.configure(configuration);self._set_cores(cores)
        self.set_depth(16 if probe else 32)
        batches=list(roots.split(self.batch_size))
        if not batches:raise ValueError('Empty segment')
        self.epoch_batches=len(batches)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        pending=deque();records=[];dispatched=0
        stop_reason=None;deadline_hit=False;guard_streak=0;guard_tick=start;deadline_origin=start if not deadline_after_batches else None
        def fill():
            nonlocal dispatched
            while stop_reason is None and dispatched<len(batches) and len(self.inflight)<self.lookahead:
                self._dispatch(dispatched,batches[dispatched],configuration.route,0,epoch)
                dispatched+=1
        def retire():
            nonlocal stop_reason,deadline_hit,guard_streak,guard_tick,deadline_origin
            pack,output,loss,before,left,right=pending.popleft()
            right.synchronize();record=pack.task.record
            if hasattr(pack.task,'cold_counter'):record['cold_rows']=int(pack.task.cold_counter)
            record.update(loss=float(loss.detach()),train_ms=left.elapsed_time(right),
                device_input_wait_ms=before.elapsed_time(left),completed_monotonic=time.monotonic())
            for name,(a,b) in pack.task.events.items():record[name+'_ms']=a.elapsed_time(b)
            if not math.isfinite(record['loss']):raise RuntimeError('Nonfinite loss')
            records.append(record)
            with self.cv:del self.inflight[pack.index]
            self.free_slots.put(pack.task.slot)
            if deadline_after_batches and len(records)==deadline_after_batches:
                deadline_origin=record['completed_monotonic']
            elapsed=time.monotonic()-deadline_origin if deadline_origin is not None else 0.
            if deadline_seconds is not None and len(records)>=4 and deadline_origin is not None and elapsed>deadline_seconds:
                deadline_hit=True
                if dispatched<len(batches):stop_reason='probe_deadline'
            if guard_rate and len(records)%64==0:
                cost=(time.monotonic()-guard_tick)/64;guard_tick=time.monotonic()
                # Ignore one queue-fill window. Low entropy is not itself a
                # guarantee that a previously good action remains fast.
                if len(records)>64:
                    guard_streak=guard_streak+1 if cost>1.25*guard_rate else 0
                if guard_streak>=2 and dispatched<len(batches):stop_reason='reuse_regressed'
            fill()
        fill();index=0
        while True:
            if len(pending)>=self.train_ahead:retire()
            if index>=dispatched:
                if pending:
                    retire();continue
                break
            tick=time.monotonic();pack=self._get(index)
            pack.task.record['host_input_wait_ms']=(time.monotonic()-tick)*1000
            before,left,right=event(),event(),event();before.record()
            torch.cuda.current_stream().wait_event(pack.ready);left.record()
            tick=time.monotonic();output,loss=self._train(pack,model,optimizer)
            # segment() bypasses Pipeline.run_epoch(), whose optimizer wrapper
            # normally publishes this completion event. Release only after the
            # backward/update submissions so the preparation stream can wait
            # before overwriting this batch's donated input storage.
            if self.pool_inputs and self.executor is None:
                self.input_pool.release(pack.task)
            right.record()
            pack.task.record['train_submit_ms']=(time.monotonic()-tick)*1000
            pending.append((pack,output,loss,before,left,right));index+=1
        end=time.monotonic()
        assert not self.inflight and not self.ready and not self.host
        assert self.free_slots.qsize()==len(self.slots)
        assert [r['batch'] for r in records]==list(range(dispatched))
        assert [r['global_batch'] for r in records]==list(range(offset,offset+dispatched))
        count=sum(b.numel() for b in batches[:dispatched])
        assert sum(r['nodes'] for r in records)==count
        return dict(epoch=epoch,seconds=end-start,cores=cores,configuration=configuration.record(),
            records=records,batches=dispatched,nodes=count,requested_batches=len(batches),
            censored=dispatched<len(batches),stop_reason=stop_reason,deadline_hit=deadline_hit,
            deadline_seconds=deadline_seconds,deadline_overshoot_seconds=max(0.,end-(deadline_origin or start)-deadline_seconds) if deadline_seconds else 0.,
            deadline_after_batches=deadline_after_batches,deadline_origin=deadline_origin,
            start_monotonic=start,end_monotonic=end,cpu_seconds=time.process_time()-cpu_start,
            gpu_peak_allocated=torch.cuda.max_memory_allocated(),gpu_peak_reserved=torch.cuda.max_memory_reserved())
