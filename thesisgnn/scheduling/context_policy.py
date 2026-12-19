"""Physical-resource-conditioned Actor candidate; ordinary PPO is unchanged.

Expert gating/parameter isolation are established ideas, not a new RL theorem.
The candidate tests whether resource-local updates help this specific runtime.
"""
import copy
import itertools

import torch
from torch import nn

from thesisgnn.scheduling.trajectory_ppo import STATE_NAMES


class VectorActor(nn.Module):
    """The same shared-space factor/residual formula, without 15 Python reductions."""
    def __init__(self,reference,hidden=None):
        super().__init__();self.actions=reference.actions
        self.factor_sizes=reference.factor_sizes
        if tuple(self.factor_sizes)!=(5,3,4) or reference.indices!=list(itertools.product(range(5),range(3),range(4))):
            raise ValueError('Qualify this candidate only on the common ordered shared action space')
        self.body=copy.deepcopy(reference.body);self.factor=copy.deepcopy(reference.factor)
        self.residual=copy.deepcopy(reference.residual)
        if hidden is not None and hidden!=self.body[0].out_features:
            # Keep the Critic's initialization RNG exactly where the original
            # reference Actor left it; width is a capacity-control intervention.
            with torch.random.fork_rng(devices=[]):
                self.body=nn.Sequential(nn.Linear(len(STATE_NAMES),hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh())
                self.factor=nn.Linear(hidden,sum(self.factor_sizes));self.residual=nn.Linear(hidden,len(self.actions))
                for layer in (self.factor,self.residual):nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,states,masks):
        hidden=self.body(states);a,r,q=self.factor(hidden).split(self.factor_sizes,-1)
        a=a.log_softmax(-1).unsqueeze(-1).unsqueeze(-1)
        r=r.log_softmax(-1).unsqueeze(-2).unsqueeze(-1)
        q=q.unsqueeze(-2).unsqueeze(-2)
        view=masks.reshape(*masks.shape[:-1],*self.factor_sizes)
        norm=torch.logsumexp(q.expand_as(view).masked_fill(~view,-1e9),-1,keepdim=True)
        # Preserve the old a+r+q-normalizer expression's operation order.
        joint=(a+r+q-norm).reshape(*masks.shape[:-1],len(self.actions))
        return (joint+self.residual(hidden)).masked_fill(~masks,-1e9)


class ResourceActor(nn.Module):
    """Four local Actors with fixed bilinear gates on *observed* CPU/cache.

    Gates use the runtime's declared 2..14 helper and 0..ceiling capacity bounds,
    never future phases or measured winning configurations. All experts begin
    as copies of the same neutral Actor; they have no shared trainable tensors.
    """
    def __init__(self,reference):
        super().__init__();self.actions=reference.actions
        self.experts=nn.ModuleList([VectorActor(reference) for _ in range(4)])
        self.last_active_experts=[]

    @staticmethod
    def gates(states):
        cpu=((states[...,STATE_NAMES.index('cores')]*14.-2.)/12.).clamp(0.,1.)
        cache=states[...,STATE_NAMES.index('feature_capacity_fraction')].clamp(0.,1.)
        return torch.stack(((1-cpu)*(1-cache),(1-cpu)*cache,cpu*(1-cache),cpu*cache),-1)

    def forward(self,states,masks):
        gates=self.gates(states);result=None;active=[]
        for index,expert in enumerate(self.experts):
            weight=gates[...,index]
            if not bool((weight>0).any()):continue
            active.append(index);part=weight.unsqueeze(-1)*expert(states,masks)
            result=part if result is None else result+part
        if result is None:raise RuntimeError('No active physical-resource expert')
        self.last_active_experts=active
        return result.masked_fill(~masks,-1e9)
