"""Prospective resource-local action curriculum, with no forced probe trials.

The policy still chooses every useful-training action. The first rollout in a
new physical resource context uses four shared-CPU endpoint configurations;
later observations unlock the unchanged complete action space. Random/memory
controls use the same curriculum so any benefit is not all credited to PPO.
"""
from thesisgnn.scheduling.adaptive_controls import Controller as BaseController
from thesisgnn.scheduling.configuration import Configuration
from thesisgnn.scheduling.shared_allocation import physical_key
from thesisgnn.scheduling.trajectory_ppo import STATE_NAMES


class ResourceStages:
    def __init__(self,actions,warm_windows=8):
        if warm_windows<0:raise ValueError('Negative curriculum length')
        self.actions=tuple(actions);self.warm_windows=warm_windows;self.completed={}
        self.endpoints=[Configuration(alpha=a,rho=r,sample_cores=14,gather_cores=0)
            for a in (0.,1.) for r in (0.,1.)]

    def restrict(self,state,allowed,cores):
        key=(int(cores),float(state[STATE_NAMES.index('feature_capacity_fraction')]))
        count=self.completed.get(key,0)
        coarse=count<self.warm_windows
        selected=list(allowed)
        if coarse:
            cpu=state[STATE_NAMES.index('pending_cpu_fraction')]>0
            gather=state[STATE_NAMES.index('pending_rho')]>0
            wanted={physical_key(c,cores,cpu,gather) for c in self.endpoints}
            selected=[i for i in allowed if physical_key(self.actions[i],cores,cpu,gather) in wanted]
            if len(selected)!=4:raise RuntimeError('Four feasible endpoint representatives required')
        if not selected:raise RuntimeError('Empty progressive action space')
        return selected,dict(resource_key=list(key),completed_before=count,
            stage='endpoints' if coarse else 'full',warm_windows=self.warm_windows,
            full_allowed_count=len(allowed),selected_allowed_count=len(selected))

    def observe(self,record):
        key=tuple(record['resource_key']);count=self.completed.get(key,0)
        if count!=record['completed_before']:raise RuntimeError('Stale or duplicate curriculum observation')
        self.completed[key]=count+1


class Controller(BaseController):
    def __init__(self,kind,actions,seed=53,rollout_windows=8,steps=8,warm_windows=None):
        suffix='-progressive'
        if not kind.endswith(suffix):raise ValueError('Expected progressive controller label')
        base=kind[:-len(suffix)]
        if base not in ('ppo-resource','linucb-memory','random'):raise ValueError('Unsupported progressive control')
        super().__init__(base,actions,seed,rollout_windows,steps)
        if not self.shared_space:raise ValueError('Progressive control requires the common shared action space')
        self.reported_kind=kind
        self.progression=ResourceStages(actions,rollout_windows if warm_windows is None else warm_windows)

    def decide(self,state,allowed,cores):
        selected,record=self.progression.restrict(state,allowed,cores)
        action,choice=super().decide(state,selected,cores)
        choice['progressive']=record
        return action,choice

    def observe(self,choice,reward,terminal=False):
        record=choice['progressive'];key=tuple(record['resource_key'])
        if self.progression.completed.get(key,0)!=record['completed_before']:
            raise RuntimeError('Unmatched curriculum observation')
        super().observe(choice,reward,terminal)
        self.progression.observe(record)
