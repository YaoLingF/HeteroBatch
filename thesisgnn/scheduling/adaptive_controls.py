"""Fixed, random, and online contextual controls on exactly the PPO runtime."""
from collections import Counter
import random

import numpy as np

from thesisgnn.scheduling.configuration import Configuration
from thesisgnn.scheduling.allocation import allocation,physical_key
from thesisgnn.scheduling.shared_allocation import physical_key as live_key
from thesisgnn.scheduling.trajectory_ppo import TrajectoryPPO,STATE_NAMES


class Controller:
    def __init__(self,kind,actions,seed=53,rollout_windows=8,steps=8):
        self.kind=kind;self.actions=tuple(actions);self.rng=random.Random(seed)
        self.overlap_learning=kind=='ppo-resource-overlap'
        deferred=kind in ('ppo-resource-threaded','ppo-resource-overlap')
        resource_variants=('ppo-resource','ppo-resource-no-generation','ppo-resource-no-cache','ppo-resource-frozen')
        if deferred:
            from thesisgnn.scheduling.async_ppo import DeferredPPO
            self.policy=DeferredPPO(actions,seed,rollout_windows,steps)
        else:self.policy=TrajectoryPPO(actions,seed,rollout_windows,steps,gamma=0. if kind in resource_variants or kind in ('ppo-myopic','ppo-physical','ppo-ridge','ppo-value-fast','ppo-vector','ppo-wide') else 1.,
            generation_state=kind not in ('ppo-no-generation','ppo-resource-no-generation'),
            cache_state=kind not in ('ppo-no-cache','ppo-resource-no-cache'),
            actor_kind='resource' if kind in resource_variants else {'ppo-physical':'physical','ppo-vector':'vector','ppo-wide':'wide'}.get(kind,'nominal'),
            learning_enabled=kind!='ppo-resource-frozen',
            critic_kind='online-ridge' if kind=='ppo-ridge' else 'online-neural' if kind=='ppo-value-fast' else 'batch-neural') if kind.startswith('ppo') else None
        self.fixed=None;self.covariance=None;self.target=None;self.observations=0;self.memory=None
        self.shared_space=any(c.gather_cores==0 for c in actions)
        if kind=='fixed-cpu':self.fixed=Configuration()
        elif kind=='fixed-gpu':self.fixed=Configuration(alpha=1.)
        elif kind=='fixed-mixed':self.fixed=Configuration(rho=.5,sample_cores=10,gather_cores=4)
        elif kind=='fixed-cpu-shared':self.fixed=Configuration(sample_cores=14,gather_cores=0)
        elif kind=='fixed-quarter-shared':self.fixed=Configuration(alpha=.25,sample_cores=14,gather_cores=0)
        elif kind=='fixed-half-shared':self.fixed=Configuration(alpha=.5,sample_cores=14,gather_cores=0)
        elif kind.startswith('fixed:'):self.fixed=self.actions[int(kind.split(':')[1])]
        elif self.policy is None and kind not in ('random','linucb','linucb-physical','linucb-memory','threshold','threshold-shared'):
            raise ValueError('Unknown controller '+kind)
        if kind in ('fixed-cpu-shared','fixed-quarter-shared','fixed-half-shared','threshold-shared','linucb-memory') and not self.shared_space:
            raise ValueError('Shared controller requires the common shared action space')
        if kind=='linucb-memory':
            from thesisgnn.scheduling.memory_control import ResourceMemoryUCB
            self.memory=ResourceMemoryUCB()

    def _fixed(self,requested,allowed,cores,state):
        if self.shared_space:
            cpu=state[STATE_NAMES.index('pending_cpu_fraction')]>0
            gather=state[STATE_NAMES.index('pending_rho')]>0
            key=live_key(requested,cores,cpu,gather)
            return next(i for i in allowed if live_key(self.actions[i],cores,cpu,gather)==key)
        return next(i for i in allowed if physical_key(self.actions[i],cores)==physical_key(requested,cores))

    def _cold_draw(self,allowed):
        groups=[(self.actions[i].alpha,self.actions[i].rho) for i in allowed]
        counts=Counter(groups)
        return self.rng.choices(allowed,weights=[1/counts[group] for group in groups],k=1)[0]

    @staticmethod
    def features(state,c,cores):
        names=dict(zip(STATE_NAMES,state));ns,ng=allocation(c,cores)
        a,r,q=c.alpha,c.rho,ng/cores
        context=(names['cores'],names['feature_capacity_fraction'],names['cold_fraction'],
            names['inflight_queue'],names['pending_cpu_fraction'],names['pending_rho'])
        x=np.asarray([1.,*np.clip(state,-4,4),a,r,q,a*r,a*q,r*q,
            abs(a-names['previous_alpha']),abs(r-names['previous_rho']),abs(c.gather_cores/14.-names['previous_gather']),
            *[k*t for k in (a,r,q) for t in context]],dtype=np.float64)
        return x/np.linalg.norm(x)

    def decide(self,state,allowed,cores):
        if self.memory is not None:return self.memory.decide(state,self.actions,allowed,cores,self._cold_draw)
        if self.policy is not None:return self.policy.decide(state,allowed)
        if self.fixed is not None:
            i=self._fixed(self.fixed,allowed,cores,state);return i,dict(action=i,requested=self.fixed.record())
        if self.kind in ('threshold','threshold-shared'):
            # Transparent development-informed rule. Prioritize GPU batching at the
            # smallest helper budget; otherwise use split cold supply. This
            # rule is a baseline, never a prior to PPO's action logits.
            b=state[STATE_NAMES.index('feature_capacity_fraction')]
            c=Configuration(alpha=1.) if cores<=3 else Configuration(rho=1.,sample_cores=10,gather_cores=4) if b<.5 else Configuration(rho=.5)
            if self.kind=='threshold-shared' and cores<=4:
                c=Configuration(alpha=.25 if cores<=2 and b<.5 else .5,sample_cores=14,gather_cores=0)
            i=self._fixed(c,allowed,cores,state);return i,dict(action=i,requested=c.record())
        if self.kind=='random':
            i=self._cold_draw(allowed);return i,dict(action=i)
        if self.kind=='linucb-physical':
            import torch
            from thesisgnn.scheduling.physical_policy import features
            raw=features(torch.tensor(state,dtype=torch.float32),self.actions).numpy()[allowed].astype(np.float64)
            candidates=raw/np.linalg.norm(raw,axis=1,keepdims=True)
        else:candidates=np.stack([self.features(state,self.actions[i],cores) for i in allowed])
        if self.covariance is None:
            self.covariance=np.eye(candidates.shape[1]);self.target=np.zeros(candidates.shape[1])
        if not self.observations:i=self._cold_draw(allowed)
        else:
            solved=np.linalg.solve(self.covariance,np.column_stack((self.target,candidates.T)))
            prediction=candidates@solved[:,0]
            uncertainty=np.sqrt(np.maximum(0.,(candidates*solved[:,1:].T).sum(axis=1)))
            i=allowed[int(np.argmax(prediction+.25*uncertainty))]
        return i,dict(action=i,features=candidates[allowed.index(i)].tolist())

    def observe(self,choice,reward,terminal=False):
        self.observations+=1
        if self.memory is not None:self.memory.observe(choice,reward)
        elif self.policy is not None:self.policy.observe(choice,reward,terminal)
        elif self.kind in ('linucb','linucb-physical'):
            x=np.asarray(choice['features']);self.covariance*=.98
            self.covariance.flat[::self.covariance.shape[0]+1]+=.02
            self.covariance+=np.outer(x,x);self.target=.98*self.target+reward*x

    def finish(self):
        if self.policy is not None:self.policy.finish()

    def learning_pending(self):
        return bool(getattr(self.policy,'pending',False))

    def learning_ready(self):
        return not self.learning_pending() or self.policy.ready()

    def learning_barrier(self):
        if self.learning_pending():self.policy.barrier()

    def close(self):
        if hasattr(self.policy,'close'):self.policy.close()
