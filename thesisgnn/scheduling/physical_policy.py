"""Shared action scoring from executable capacities and current demand.

All coefficients are learned online. The feature map uses public runtime
semantics, not a profile table or hand-written cost/rule logits. A nominal
action whose physical effect is identical has an identical representation.
Demand fractions are proxies: unequal batch sizes mean they are not measured
PCIe bytes or guaranteed service-time predictions.
"""
import torch
from torch import nn

from thesisgnn.scheduling.trajectory_ppo import STATE_NAMES


ACTION_NAMES=(
    'alpha','rho','alpha_rho','cpu_sample_capacity','gather_affinity_capacity',
    'gather_copy_parallelism','shared_cpu_overlap','cpu_sample_demand_per_cpu',
    'pending_sample_demand_per_cpu','cpu_local_dma_fraction','gpu_id_return_fraction',
    'dma_demand_per_cpu','pending_dma_demand_per_cpu','uva_fraction',
    'sample_worker_imbalance','sample_stage_live','gather_stage_live')
INTERACTION_NAMES=(
    'sample_demand_times_observed_cpu_service','dma_demand_times_observed_gather_service',
    'gpu_sample_demand_times_observed_gpu_service','uva_demand_times_observed_supply_service',
    'id_return_times_cold_fraction','dma_times_cold_fraction','uva_times_cold_fraction',
    'sample_demand_times_input_rows','dma_demand_times_input_rows',
    'gpu_sample_demand_times_edges','shared_overlap_times_pending_cpu',
    'shared_overlap_times_pending_gather')
FEATURE_NAMES=('bias',)+STATE_NAMES+ACTION_NAMES+INTERACTION_NAMES


def features(states,actions,workers=12):
    """Return (..., actions, features), on CPU, without observing future work."""
    if states.shape[-1]!=len(STATE_NAMES):raise ValueError('Wrong physical-policy state')
    if states.device.type!='cpu':raise ValueError('Policy runs on CPU')
    idx={n:i for i,n in enumerate(STATE_NAMES)}
    # Clipping is a declared representation choice, shared by the contextual
    # control. Raw states remain in the output log for independent inspection.
    state=states.clamp(-4.,4.)
    cores=(states[...,idx['cores']]*14.).round().clamp(2,14).unsqueeze(-1)
    alpha=torch.tensor([c.alpha for c in actions],dtype=states.dtype)
    rho=torch.tensor([c.rho for c in actions],dtype=states.dtype)
    quota=torch.tensor([c.gather_cores for c in actions],dtype=states.dtype)
    shape=states.shape[:-1]+(len(actions),)
    a=alpha.expand(shape);r=rho.expand(shape)
    # Integer ratios avoid FP32 half-way rounding disagreeing with Python's
    # round(C*q/14) in the actual allocation function.
    numerator=cores*quota;whole=(numerator/14.).floor();rem=numerator-whole*14.
    rounded=whole+(rem>7.).to(states.dtype)+((rem==7.) & (whole.remainder(2.)==1.)).to(states.dtype)
    gather=rounded.clamp_min(1.).minimum(cores-1.)
    shared=(quota==0).expand(shape)
    gather=torch.where(shared,torch.zeros_like(gather),gather)
    sample=cores-gather
    pending_cpu=states[...,idx['pending_cpu_fraction']].unsqueeze(-1).expand(shape)
    pending_dma=states[...,idx['pending_rho']].unsqueeze(-1).expand(shape)
    sample_live=(a<1.) | (pending_cpu>0.)
    gather_live=(r>0.) | (pending_dma>0.)
    sample_capacity=sample.clamp_max(workers)
    gather_affinity=torch.where(shared,cores.expand(shape),gather)
    copy_parallelism=(2.*(gather/2.).floor().clamp_min(1.)).minimum(gather_affinity)
    sc=torch.where(sample_live,sample_capacity,torch.zeros_like(sample_capacity))
    gc=torch.where(gather_live,gather_affinity,torch.zeros_like(gather_affinity))
    cp=torch.where(gather_live,copy_parallelism,torch.zeros_like(copy_parallelism))
    overlap=(shared & sample_live & gather_live).to(states.dtype)
    sd=(1.-a)/sample_capacity
    pd=pending_cpu/sample_capacity
    gd=r/copy_parallelism.clamp_min(1.)
    pg=pending_dma/copy_parallelism.clamp_min(1.)
    local=r.minimum(1.-a);returned=(r-(1.-a)).clamp_min(0.)
    imbalance=torch.where(sample_live,(workers/sample).ceil()/workers,torch.zeros_like(sample))
    action=torch.stack((a,r,a*r,sc/workers,gc/14.,cp/14.,overlap,sd,pd,local,returned,
        gd,pg,1.-r,imbalance,sample_live.to(states.dtype),gather_live.to(states.dtype)),-1)
    def s(name):return state[...,idx[name]].unsqueeze(-1).expand(shape)
    interaction=torch.stack((sd*s('cpu_sample_thread'),gd*s('cpu_gather'),
        a*s('gpu_sample'),(1.-r)*s('gpu_supply'),returned*s('cold_fraction'),
        r*s('cold_fraction'),(1.-r)*s('cold_fraction'),sd*s('input_rows'),
        gd*s('input_rows'),a*s('edges'),overlap*pending_cpu,overlap*pending_dma),-1)
    expanded=state.unsqueeze(-2).expand(states.shape[:-1]+(len(actions),len(STATE_NAMES)))
    result=torch.cat((torch.ones_like(a).unsqueeze(-1),expanded,action,interaction),-1)
    if result.shape[-1]!=len(FEATURE_NAMES):raise AssertionError('Feature contract changed')
    return result


class PhysicalActor(nn.Module):
    """One shared scorer, neutral route prior, no action-index parameters."""
    def __init__(self,actions):
        super().__init__();self.actions=tuple(actions)
        self.body=nn.Sequential(nn.Linear(len(FEATURE_NAMES),64),nn.Tanh(),
            nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
        nn.init.zeros_(self.body[-1].weight);nn.init.zeros_(self.body[-1].bias)
        self.groups={pair:[i for i,c in enumerate(actions) if (c.alpha,c.rho)==pair]
            for pair in dict.fromkeys((c.alpha,c.rho) for c in actions)}

    def forward(self,states,masks):
        scores=self.body(features(states,self.actions)).squeeze(-1)
        # The base measure gives each (alpha,rho) route the same cold-start
        # mass, independent of how many distinct CPU placements it has.
        counts={pair:masks[...,indices].sum(-1).clamp_min(1).to(scores.dtype)
            for pair,indices in self.groups.items()}
        base=torch.stack([counts[c.alpha,c.rho].log() for c in self.actions],-1)
        return (scores-base).masked_fill(~masks,-1e9)
