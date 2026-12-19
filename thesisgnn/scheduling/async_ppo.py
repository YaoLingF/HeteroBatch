"""A private CPU learner with explicit, on-policy commit barriers.

This changes execution, not the Actor or PPO objective. The runtime must not
dispatch a new action until ready; it may retire already-dispatched GNN work.
Epoch/finish barriers keep learner work inside measured intervals. This module
alone does not provide training overlap or prove a speedup.
"""
import copy
import hashlib
import math
import os
import threading
import time
import traceback

import torch
from torch.distributions import Categorical

from thesisgnn.scheduling.trajectory_ppo import TrajectoryPPO


class DeferredPPO:
    def __init__(self,actions,seed=53,rollout_windows=8,steps=8):
        self.learner=TrajectoryPPO(actions,seed,rollout_windows,steps,gamma=0.,
            actor_kind='resource',critic_kind='batch-neural')
        self.actions=tuple(actions);self.rollout_windows=rollout_windows;self.steps=steps
        self.actor_kind='resource';self.critic_kind='batch-neural';self.gamma=0.
        self.critic_online_observations=0;self.critic_online_fit_seconds=0.
        self.actor=copy.deepcopy(self.learner.actor);self.critic=copy.deepcopy(self.learner.critic)
        self.rng=torch.Generator().manual_seed(seed)
        self.initial_digest=self.learner.initial_digest
        self.version=0;self.total_transitions=0;self.buffer=[]
        self._thread=None;self._ready=threading.Event();self._ready.set();self._error=None
        self.policy_cpu_ids=tuple(sorted(os.sched_getaffinity(0)))
        self.update_intervals=[];self.commit_seconds=0.;self.wait_seconds=0.
        assert self.digest()==self.initial_digest

    @property
    def updates(self):return self.learner.updates

    @property
    def critic_gradient_steps(self):return self.learner.critic_gradient_steps

    @property
    def pending(self):return self._thread is not None

    def ready(self):
        if self._ready.is_set() and self._error is not None:
            raise RuntimeError('Deferred PPO learner failed:\n'+self._error)
        return self._ready.is_set()

    def _launch(self):
        if not self.buffer:return
        if self.pending:raise RuntimeError('Only one on-policy update may be pending')
        assert all(row['version']==self.version for row in self.buffer)
        assert self.learner.version==self.version
        self.learner.buffer=self.buffer;self.buffer=[]
        self._ready.clear();self._error=None
        version=self.version
        def work():
            start=time.monotonic()
            try:
                # Only bind this thread. affinity_main() would rebind every
                # existing sampler/GPU-preparation/main thread and is invalid.
                os.sched_setaffinity(0,self.policy_cpu_ids)
                with torch.autograd.set_multithreading_enabled(False):
                    self.learner._update(0.)
            except BaseException:
                self._error=traceback.format_exc()
            finally:
                self.update_intervals.append(dict(version=version,start_monotonic=start,
                    end_monotonic=time.monotonic(),cpu_ids=list(os.sched_getaffinity(0)),
                    failed=self._error is not None))
                self._ready.set()
        self._thread=threading.Thread(target=work,name='ppo-private-learner',daemon=False)
        self._thread.start()

    def barrier(self):
        if not self.pending:return
        start=time.monotonic();self._thread.join();self.wait_seconds+=time.monotonic()-start
        if self._error is not None:
            raise RuntimeError('Deferred PPO learner failed:\n'+self._error)
        assert self.learner.version==self.version+1
        tick=time.monotonic()
        # Inference never reads parameters or optimizer state being updated.
        self.actor=copy.deepcopy(self.learner.actor);self.critic=copy.deepcopy(self.learner.critic)
        self.version=self.learner.version;self.commit_seconds+=time.monotonic()-tick
        self._thread=None

    def decide(self,state,allowed):
        self.barrier()
        state=self.learner._state(state)
        masks=[i in allowed for i in range(len(self.actions))]
        if not any(masks):raise ValueError('Empty physical action mask')
        with torch.no_grad():
            distribution=Categorical(logits=self.actor(torch.tensor(state),torch.tensor(masks)))
            action=int(torch.multinomial(distribution.probs,1,generator=self.rng))
            value=float(self.critic(torch.tensor(state)))
        return action,dict(state=state,mask=masks,action=action,
            logp=float(distribution.log_prob(torch.tensor(action))),value=value,version=self.version,
            entropy=float(distribution.entropy()),probabilities=distribution.probs.tolist())

    def observe(self,choice,reward,terminal=False):
        if self.pending:raise RuntimeError('Commit learning before accepting a new sampled window')
        if choice['version']!=self.version:raise RuntimeError('Stale Actor sample')
        if not math.isfinite(reward):raise ValueError('Nonfinite reward')
        self.buffer.append(dict(choice,reward=reward,terminal=terminal));self.total_transitions+=1
        if len(self.buffer)==self.rollout_windows:self._launch()

    def finish(self):
        self.barrier()
        if self.buffer:self._launch();self.barrier()

    def close(self):
        # Failure cleanup joins existing work but does not start learning on
        # residual samples from an aborted run.
        if self._thread is not None:self._thread.join();self._thread=None

    def digest(self):
        return hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in self.actor.state_dict().values())).hexdigest()

    def checkpoint(self):
        if self.pending or self.buffer:raise RuntimeError('Finish learning before a final checkpoint')
        self.learner.total_transitions=self.total_transitions
        result=self.learner.checkpoint()
        result.update(learning_execution='private-learner-deferred-commit',
            update_intervals=self.update_intervals,commit_seconds=self.commit_seconds,
            policy_wait_seconds=self.wait_seconds,policy_cpu_ids=self.policy_cpu_ids)
        return result
