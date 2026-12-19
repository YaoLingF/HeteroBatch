"""Window decisions on a live pipeline; only natural epoch boundaries drain."""
from collections import deque
import math
import time

import torch

from thesisgnn.runtime.continual import Runtime as Previous
from thesisgnn.runtime.batch import event
from thesisgnn.scheduling.allocation import physical_action_indices,allocation
from thesisgnn.scheduling.trajectory_ppo import STATE_NAMES


class Runtime(Previous):
    def allowed_actions(self,actions,cores):
        return physical_action_indices(actions,cores)

    def _dispatch(self,index,roots,action,generation,epoch):
        super()._dispatch(index,roots,action,generation,epoch)
        if getattr(self,'controller_action',None) is not None:
            with self.cv:
                self.inflight[index].record.update(controller_action=self.controller_action,
                    cache_generation=self.cache_generation)

    def control_state(self,records,cores,cache_fraction,progress,cache_changed,hardware,admission_budget):
        def mean(key):
            values=[r[key] for r in records if key in r]
            return sum(values)/max(1,len(values))
        with self.cv:
            pending=list(self.inflight.values());ready_ids=set(self.ready);host_rows={i:x[3] for i,x in self.host.items()}
        ready=len(ready_ids);host=len(host_rows)
        ages=[0]*4
        debt=[0]*5;known_cold=known_dma=0.
        for task in pending:
            ages[min(3,max(0,self.generation-task.generation))]+=1
            if task.record.get('training_submitted'):debt[4]+=1
            elif task.index in host_rows:debt[2]+=1
            elif task.index not in ready_ids:
                if task.record.get('prepare_claimed'):debt[3]+=1
                else:debt[0 if task.mode=='cpu' else 1]+=1
            # A not-yet-read CUDA counter is not a zero-cold observation.
            rows=host_rows.get(task.index)
            if rows is None and not hasattr(task,'cold_counter'):rows=task.record.get('cold_rows')
            if rows is not None:known_cold+=rows;known_dma+=rows*task.rho
        count=max(1,len(pending));c=self.configuration
        state=[cores/14.,cache_fraction,self.features.raw.shape[1]/256.,progress,float(not records),
            mean('cpu_sample_thread_ms')/100.,mean('cpu_sample_ms')/100.,mean('cpu_gather_ms')/100.,
            mean('gpu_sample_ms')/100.,(mean('gpu_supply_ms')+mean('direct_aggregate_ms'))/100.,mean('train_ms')/100.,
            mean('host_input_wait_ms')/100.,mean('input_nodes')/1e6,mean('sampled_edges')/1e6,
            mean('cold_rows')/max(1.,mean('input_nodes')),getattr(self,'last_window_rate',0.)/.01,
            ready/len(self.slots),len(pending)/self.lookahead,host/self.lookahead,
            sum(t.mode=='cpu' for t in pending)/count,sum(t.rho for t in pending)/count,
            *[a/count for a in ages],*[v/self.lookahead for v in debt],known_cold/1e6,known_dma/1e6,admission_budget,
            c.alpha,c.rho,c.gather_cores/14.,
            (hardware.get('process_cpu_budget_pct') or 0)/100.,(hardware.get('gpu_util_pct') or 0)/100.,
            (hardware.get('pcie_rx_kb_s') or 0)/16e6,(hardware.get('pcie_tx_kb_s') or 0)/16e6,
            (hardware.get('gpu_used_bytes') or 0)/max(1,hardware.get('gpu_total_bytes') or 1),float(cache_changed),
            float(self.model_kind=='sage'),float(self.model_kind=='gcn'),float(self.model_kind=='gat')]
        assert len(state)==len(STATE_NAMES)
        return state,dict(inflight=len(pending),ready=ready,cpu_ready=host,pending_ages=ages,
            pending_stages=debt,known_pending_cold_rows=known_cold,known_pending_dma_rows=known_dma,
            observed_completed_batches=len(records),resource_cores=cores,cache_fraction=cache_fraction)

    def controlled_epoch(self,model,optimizer,roots,epoch,actions,controller,cores,cache_generation,
                         cache_fraction,window=32,prefix_seconds=0.,cache_changed=False,terminal=False,
                         hardware=lambda:{},validate=None,wall_start=None,lookahead=32,score_discard=0,
                         record_training_gaps=False):
        if self.inflight or self.ready or self.host:raise RuntimeError('Previous epoch not retired')
        if window<self.train_ahead:raise ValueError('Window smaller than submitted training depth')
        if not 0<=score_discard<window:raise ValueError('Invalid discarded prefix')
        if score_discard and lookahead>score_discard:
            raise ValueError('A tail score must wait for the old admission horizon')
        if getattr(controller,'overlap_learning',False) and lookahead>window:
            raise ValueError('Deferred learning must commit before a complete next window')
        self.batch_offset=0;self.prepared_indices.clear();self.next_prepare=0
        self.quota=.5;self.generation=0;self.cache_generation=cache_generation
        self.set_depth(lookahead);batches=list(roots.split(self.batch_size));self.epoch_batches=len(batches)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        if wall_start is not None:prefix_seconds=start-wall_start
        origin=start-prefix_seconds
        records=[];windows=[];pending=deque();window_rows=[];dispatched=0
        decision_pending=False;decision_previous=[];deferred_retirements=0;previous_right=None
        learning_commits=[]
        def decide(previous):
            state,observation=self.control_state(previous,cores,cache_fraction,len(records)/len(batches),cache_changed and not records,hardware(),
                min(1.,(len(batches)-dispatched)/window))
            # A new pure-GPU route does not make old CPU/gather work vanish.
            # The shared runtime therefore deduplicates against live work.
            allowed=self.allowed_actions(actions,cores)
            tick=time.monotonic();index,choice=controller.decide(state,allowed,cores)
            if index not in allowed:raise RuntimeError('Controller selected a duplicate or invalid physical action')
            c=actions[index]
            if cores!=self.available_cpu_cores or allocation(c,cores)!=(self.actual_sample_cores,self.actual_gather_cores):
                self.configuration=c;self._set_cores(cores)
            else:self.configuration=c
            self.controller_action=index
            return state,observation,index,choice,time.monotonic()-tick
        state,observation,index,choice,control_seconds=decide([])
        def fill():
            nonlocal dispatched
            # Keep existing work alive, but never admit an extra stale-policy
            # action while the private learner owns this policy version.
            if decision_pending:return
            while dispatched<len(batches) and len(self.inflight)<self.lookahead:
                self._dispatch(dispatched,batches[dispatched],actions[index].route,self.generation,epoch)
                dispatched+=1
        def settle_decision(wait=False):
            nonlocal decision_pending,state,observation,index,choice,control_seconds
            if not decision_pending:return
            busy=getattr(controller,'learning_pending',lambda:False)()
            if busy and getattr(controller,'overlap_learning',False) and not wait and not controller.learning_ready():return
            tick=time.monotonic()
            if busy:controller.learning_barrier()
            barrier_seconds=time.monotonic()-tick if busy else 0.
            state,observation,index,choice,control_seconds=decide(decision_previous)
            control_seconds+=barrier_seconds
            observation['learning_deferred_retirements']=deferred_retirements
            observation['learning_commit_seconds']=barrier_seconds
            if busy:
                learning_commits.append(dict(generation=self.generation,retired_old_batches=deferred_retirements,
                    first_unadmitted_batch=dispatched,completed_batches=len(records),
                    wait_requested=wait,commit_monotonic=time.monotonic(),policy_version=choice['version']))
            assert deferred_retirements<self.lookahead
            decision_pending=False;fill()
        fill()
        def retire():
            nonlocal origin,window_rows,state,observation,index,choice,control_seconds
            nonlocal decision_pending,decision_previous,deferred_retirements
            pack,loss,before,left,right,preceding=pending.popleft();right.synchronize();r=pack.task.record
            if hasattr(pack.task,'cold_counter'):r['cold_rows']=int(pack.task.cold_counter)
            r.update(loss=float(loss.detach()),train_ms=left.elapsed_time(right),device_input_wait_ms=before.elapsed_time(left),
                completed_monotonic=time.monotonic())
            if preceding is not None:r['train_stream_gap_ms']=preceding.elapsed_time(before)
            for name,(a,b) in pack.task.events.items():r[name+'_ms']=a.elapsed_time(b)
            record_stage_events=getattr(self,'record_stage_events',None)
            if record_stage_events is not None:record_stage_events(pack,left,right)
            if not math.isfinite(r['loss']):raise RuntimeError('Nonfinite loss')
            records.append(r);window_rows.append(r)
            if decision_pending:deferred_retirements+=1
            with self.cv:del self.inflight[pack.index]
            self.free_slots.put(pack.task.slot)
            # Do not sample a no-op alpha/rho choice after all batches have
            # already been admitted. Attribute the final drain to the last
            # actual decision and keep its true (possibly longer) duration.
            if (len(window_rows)>=window and dispatched<len(batches)) or len(records)==len(batches):
                end=time.monotonic();duration=end-origin;count=len(window_rows)
                # Adding the fixed amount of completed useful work preserves the
                # undiscounted total-time objective; this is a scale, not profiling.
                reward=(count*.01-duration)/(window*.01)
                score=None
                if score_discard:
                    # Useful training is never discarded. Only the score omits
                    # the old-route/fill prefix, identically for all controls.
                    # Complete window wall time (incl migration/control) stays
                    # in net_seconds; a tail reward is a surrogate, not an
                    # algebraically equivalent total-time objective.
                    used=window_rows[score_discard:]
                    interval=used[-1]['completed_monotonic']-window_rows[score_discard-1]['completed_monotonic']
                    reward=1.-interval/(len(used)*.01)
                    score=dict(discarded=score_discard,scored=len(used),seconds=interval,
                        seconds_per_batch=interval/len(used),
                        old_generation_in_tail=sum(r['generation']!=self.generation for r in used))
                row=dict(state=state,observation=observation,action=index,choice=choice,seconds=duration,
                    reward=reward,completed=count,first_batch=len(records)-count,last_batch=len(records)-1,
                    configuration=actions[index].record(),generation=self.generation,control_seconds=control_seconds,
                    old_action_batches=sum(r['generation']!=self.generation for r in window_rows),
                    actual_gpu_batches=sum(r['mode']=='gpu' for r in window_rows),
                    at_decision_inflight=observation['inflight'],score=score)
                windows.append(row);self.last_window_rate=duration/count
                controller.observe(choice,reward,terminal and len(records)==len(batches))
                origin=end
                if len(records)<len(batches):
                    self.generation+=1;decision_previous=window_rows
                    decision_pending=True;deferred_retirements=0
                window_rows=[]
                settle_decision()
            fill()
        for batch in range(len(batches)):
            if len(pending)>=self.train_ahead:retire()
            # If old admitted work is exhausted, wait rather than deadlocking
            # _get() on a batch for which no task has been dispatched yet.
            settle_decision(wait=batch>=dispatched)
            tick=time.monotonic();pack=self._get(batch);pack.task.record['host_input_wait_ms']=(time.monotonic()-tick)*1000
            # Experimental bounded preparation is separate from waiting for this
            # input and precedes model-event timing. It never admits new work.
            prepare_successor=getattr(self,'prepare_successor',None)
            if prepare_successor is not None:prepare_successor(pack)
            before,left,right=event(),event(),event();before.record()
            torch.cuda.current_stream().wait_event(pack.ready);left.record()
            if validate is not None:validate(pack)
            pack.task.record['training_submitted']=True
            if getattr(controller,'overlap_learning',False):
                pack.task.record['learner_pending_at_submit']=controller.learning_pending()
                pack.task.record['learner_busy_at_submit']=controller.learning_pending() and not controller.learning_ready()
            _,loss=self._train(pack,model,optimizer)
            if self.pool_inputs and self.executor is None:self.input_pool.release(pack.task)
            right.record();pending.append((pack,loss,before,left,right,previous_right))
            previous_right=right if record_training_gaps else None
        while pending:retire()
        # A worker started by the final observe must finish before the epoch
        # timer stops; logging, validation and migrations cannot hide learning.
        tick=time.monotonic()
        getattr(controller,'learning_barrier',lambda:None)()
        epoch_learning_barrier_seconds=time.monotonic()-tick
        end=time.monotonic();self.training_pack=None;self.controller_action=None
        assert not self.inflight and not self.ready and not self.host
        assert self.free_slots.qsize()==len(self.slots)
        assert [r['global_batch'] for r in records]==list(range(len(batches)))
        assert sum(r['nodes'] for r in records)==roots.numel()
        assert {r['cache_generation'] for r in records}=={cache_generation}
        assert {r['generation'] for r in records}=={w['generation'] for w in windows}
        return dict(epoch=epoch,seconds=end-start+prefix_seconds,runtime_seconds=end-start,records=records,windows=windows,
            prefix_seconds=prefix_seconds,final_bookkeeping_seconds=end-origin,batches=len(records),nodes=roots.numel(),
            lookahead=lookahead,score_discard=score_discard,
            learning_commits=learning_commits,epoch_learning_barrier_seconds=epoch_learning_barrier_seconds,
            training_stream_gaps_recorded=record_training_gaps,
            start_monotonic=start,end_monotonic=end,
            gpu_peak_allocated=torch.cuda.max_memory_allocated(),gpu_peak_reserved=torch.cuda.max_memory_reserved())
