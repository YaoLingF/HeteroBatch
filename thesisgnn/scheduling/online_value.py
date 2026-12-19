"""Cold-start state-only value tracker; no action or measured-cost prior.

This is ordinary discounted ridge regression used as a policy baseline.
Prediction must precede the current action/reward; numerical prediction gains
do not by themselves establish gradient-variance or hardware-speed gains.
"""
import torch
from torch import nn


class StateRidge(nn.Module):
    def __init__(self,dimensions,forget=.98):
        super().__init__();self.dimensions=dimensions;self.forget=forget
        self.register_buffer('covariance',torch.eye(dimensions+1,dtype=torch.float64))
        self.register_buffer('target',torch.zeros(dimensions+1,dtype=torch.float64))
        self.register_buffer('observations',torch.zeros((),dtype=torch.int64))

    def encode(self,states):
        if states.device.type!='cpu' or states.shape[-1]!=self.dimensions:
            raise ValueError('State-only CPU baseline contract')
        values=states.clamp(-4.,4.).double()
        x=torch.cat((torch.ones_like(values[...,:1]),values),-1)
        return x/x.norm(dim=-1,keepdim=True)

    def forward(self,states):
        x=self.encode(states)
        coefficients=torch.linalg.solve(self.covariance,self.target)
        return (x@coefficients).unsqueeze(-1).to(states.dtype)

    @torch.no_grad()
    def update(self,state,reward):
        x=self.encode(state)
        if x.ndim!=1 or not torch.isfinite(x).all() or not torch.isfinite(torch.tensor(reward)):
            raise ValueError('One finite observed state/reward required')
        self.covariance.mul_(self.forget)
        self.covariance.diagonal().add_(1.-self.forget)
        self.covariance.add_(torch.outer(x,x))
        self.target.mul_(self.forget).add_(x*reward)
        self.observations.add_(1)
