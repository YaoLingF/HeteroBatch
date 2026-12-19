"""Zero-offline PPO on useful-training windows, with real temporal advantages.

This reuses the standard clipped PPO/GAE method. No surrogate profile, rule
logit prior, checkpoint, or forced five-anchor search is loaded. The system
contribution must be assessed through the observation/runtime ablations.
"""
import hashlib
import math
import time

import torch
from torch import nn
from torch.distributions import Categorical


STATE_NAMES=(
    'cores','feature_capacity_fraction','feature_width','epoch_progress','initial_window',
    'cpu_sample_thread','cpu_sample_wall','cpu_gather','gpu_sample','gpu_supply','gpu_train',
    'host_input_wait','input_rows','edges','cold_fraction','previous_rate',
    'ready_queue','inflight_queue','cpu_ready_queue','pending_cpu_fraction','pending_rho',
    'pending_age0','pending_age1','pending_age2','pending_age3plus',
    'pending_cpu_production','pending_gpu_production','pending_host_ready','pending_device_preparation',
    'pending_training','known_pending_cold_rows','known_pending_dma_rows','admission_budget',
    'previous_alpha','previous_rho','previous_gather','cpu_util','gpu_util','pcie_rx','pcie_tx',
    'memory_used','cache_changed','kind_sage','kind_gcn','kind_gat')
GENERATION_INDICES=tuple(STATE_NAMES.index(n) for n in ('pending_cpu_fraction','pending_rho',
    'pending_age0','pending_age1','pending_age2','pending_age3plus','pending_cpu_production','pending_gpu_production',
    'pending_host_ready','pending_device_preparation','pending_training','known_pending_cold_rows','known_pending_dma_rows'))


class Actor(nn.Module):
    def __init__(self,actions):
        super().__init__();self.actions=tuple(actions)
        self.body=nn.Sequential(nn.Linear(len(STATE_NAMES),64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.alpha_values=tuple(sorted({c.alpha for c in actions}))
        self.rho_values=tuple(sorted({c.rho for c in actions}))
        self.quota_values=tuple(dict.fromkeys((c.sample_cores,c.gather_cores) for c in actions))
        self.factor_sizes=(len(self.alpha_values),len(self.rho_values),len(self.quota_values))
        self.factor=nn.Linear(64,sum(self.factor_sizes));self.residual=nn.Linear(64,len(actions))
        for layer in (self.factor,self.residual):nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.indices=[(self.alpha_values.index(c.alpha),self.rho_values.index(c.rho),
            self.quota_values.index((c.sample_cores,c.gather_cores))) for c in actions]
        self.groups={pair:[n for n,(i,j,_) in enumerate(self.indices) if (i,j)==pair]
            for pair in dict.fromkeys((i,j) for i,j,_ in self.indices)}

    def forward(self,states,masks):
        hidden=self.body(states);a,r,q=self.factor(hidden).split(self.factor_sizes,-1)
        a=a.log_softmax(-1);r=r.log_softmax(-1)
        # Normalize quota choices separately inside each(alpha,rho) group.
        # Shared placement and old in-flight work change the number of legal
        # quotas by group; an unconditioned softmax would bias route priors.
        q_logits=torch.stack([q[...,k] for _,_,k in self.indices],-1)
        normalizers={pair:torch.logsumexp(q_logits[...,indices].masked_fill(~masks[...,indices],-1e9),-1)
            for pair,indices in self.groups.items()}
        logits=torch.stack([a[...,i]+r[...,j]+q[...,k]-normalizers[i,j] for i,j,k in self.indices],-1)
        return (logits+self.residual(hidden)).masked_fill(~masks,-1e9)


def generalized_advantages(rewards,values,terminals,bootstrap,gamma=1.,lam=.95):
    """Temporal GAE. A resource boundary is not an episode terminal."""
    advantages=[0.]*len(rewards);last=0.;next_value=bootstrap
    for i in reversed(range(len(rewards))):
        live=not terminals[i]
        delta=rewards[i]+gamma*next_value*live-values[i]
        last=delta+gamma*lam*live*last;advantages[i]=last;next_value=values[i]
    return advantages,[a+v for a,v in zip(advantages,values)]


class TrajectoryPPO:
    def __init__(self,actions,seed=53,rollout_windows=8,steps=8,gamma=1.,generation_state=True,cache_state=True,actor_kind='nominal',critic_kind='batch-neural',learning_enabled=True):
        self.actions=tuple(actions);self.rollout_windows=rollout_windows;self.steps=steps
        self.gamma=gamma;self.generation_state=generation_state;self.cache_state=cache_state
        self.learning_enabled=bool(learning_enabled)
        if actor_kind not in ('nominal','physical','vector','wide','resource'):raise ValueError('Unknown Actor representation')
        self.actor_kind=actor_kind
        if critic_kind not in ('batch-neural','online-neural','online-ridge'):raise ValueError('Unknown value tracker')
        if critic_kind!='batch-neural' and gamma!=0.:raise ValueError('Online value screen uses one-window reward, gamma=0')
        self.critic_kind=critic_kind;self.critic_online_observations=0
        self.critic_online_fit_seconds=0.;self.critic_gradient_steps=0
        with torch.random.fork_rng(devices=[]):
            # torch.manual_seed also resets CUDA, which would alter the GNN's
            # dropout stream even though this policy is entirely on CPU.
            torch.random.default_generator.manual_seed(seed)
            if actor_kind=='physical':
                from thesisgnn.scheduling.physical_policy import PhysicalActor
                self.actor=PhysicalActor(actions)
            elif actor_kind in ('vector','wide','resource'):
                from thesisgnn.scheduling.context_policy import VectorActor,ResourceActor
                reference=Actor(actions)
                self.actor=ResourceActor(reference) if actor_kind=='resource' else VectorActor(reference,166 if actor_kind=='wide' else None)
            else:self.actor=Actor(actions)
            if critic_kind=='online-ridge':
                from thesisgnn.scheduling.online_value import StateRidge
                self.critic=StateRidge(len(STATE_NAMES))
            else:
                self.critic=nn.Sequential(nn.Linear(len(STATE_NAMES),64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
                nn.init.zeros_(self.critic[-1].weight);nn.init.zeros_(self.critic[-1].bias)
        self.optimizer=torch.optim.Adam(self.actor.parameters(),lr=.001)
        self.value_optimizer=torch.optim.Adam(self.critic.parameters(),lr=.001) if critic_kind!='online-ridge' else None
        self.rng=torch.Generator().manual_seed(seed);self.buffer=[];self.updates=[]
        self.version=0;self.total_transitions=0;self.initial_digest=self.digest()

    def _state(self,state):
        values=list(state)
        if len(values)!=len(STATE_NAMES):raise ValueError('Wrong state contract')
        if not self.generation_state:
            for i in GENERATION_INDICES:values[i]=0.
        if not self.cache_state:
            for name in ('feature_capacity_fraction','cache_changed'):values[STATE_NAMES.index(name)]=0.
        return values

    def decide(self,state,allowed):
        state=self._state(state);masks=[i in allowed for i in range(len(self.actions))]
        if not any(masks):raise ValueError('Empty physical action mask')
        if len(self.buffer)>=self.rollout_windows:
            with torch.no_grad():bootstrap=float(self.critic(torch.tensor(state)))
            self._update(bootstrap)
        with torch.no_grad():
            distribution=Categorical(logits=self.actor(torch.tensor(state),torch.tensor(masks)))
            action=int(torch.multinomial(distribution.probs,1,generator=self.rng))
            value=float(self.critic(torch.tensor(state)))
        return action,dict(state=state,mask=masks,action=action,logp=float(distribution.log_prob(torch.tensor(action))),
            value=value,version=self.version,entropy=float(distribution.entropy()),probabilities=distribution.probs.tolist())

    def observe(self,choice,reward,terminal=False):
        if choice['version']!=self.version:raise RuntimeError('Stale Actor sample')
        if not math.isfinite(reward):raise ValueError('Nonfinite useful-training reward')
        self.total_transitions+=1
        # Frozen-policy ablation keeps the same initial Actor, inference, mask
        # and sampling RNG; it neither fits a Critic nor retains unused data.
        if not self.learning_enabled:return
        self.buffer.append(dict(choice,reward=reward,terminal=terminal))
        if self.critic_kind!='batch-neural':
            tick=time.monotonic();state=torch.tensor(choice['state'])
            if self.critic_kind=='online-ridge':self.critic.update(state,reward)
            else:
                for _ in range(self.steps):
                    loss=(self.critic(state).squeeze(-1)-reward).square()
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite online value objective')
                    self.value_optimizer.zero_grad();loss.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(),.5);self.value_optimizer.step()
                    self.critic_gradient_steps+=1
            self.critic_online_observations+=1;self.critic_online_fit_seconds+=time.monotonic()-tick

    def _update(self,bootstrap):
        if not self.buffer:return
        start=time.monotonic()
        samples=self.buffer
        if any(s['version']!=self.version for s in samples):raise RuntimeError('Mixed behavior versions')
        states=torch.tensor([s['state'] for s in samples]);masks=torch.tensor([s['mask'] for s in samples])
        actions=torch.tensor([s['action'] for s in samples]);old=torch.tensor([s['logp'] for s in samples])
        raw_adv,targets=generalized_advantages([s['reward'] for s in samples],[s['value'] for s in samples],
            [s['terminal'] for s in samples],bootstrap,self.gamma)
        advantages=torch.tensor(raw_adv);advantages=(advantages-advantages.mean())/advantages.std(unbiased=False).clamp_min(1e-6)
        targets=torch.tensor(targets)
        with torch.no_grad():replay_error=float((Categorical(logits=self.actor(states,masks)).log_prob(actions)-old).abs().max())
        if replay_error>2e-5:raise RuntimeError('Behavior-policy replay mismatch')
        actor_losses=[];value_losses=[]
        for _ in range(self.steps):
            distribution=Categorical(logits=self.actor(states,masks));ratio=(distribution.log_prob(actions)-old).exp()
            actor_loss=-torch.minimum(ratio*advantages,ratio.clamp(.8,1.2)*advantages).mean()-.01*distribution.entropy().mean()
            value_loss=(self.critic(states).squeeze(-1)-targets).square().mean() if self.critic_kind=='batch-neural' else None
            if not torch.isfinite(actor_loss) or value_loss is not None and not torch.isfinite(value_loss):raise RuntimeError('Nonfinite PPO objective')
            # Inactive experts must have grad=None: a zero gradient would still
            # let Adam momentum change an expert on an unrelated resource state.
            self.optimizer.zero_grad(set_to_none=True);actor_loss.backward();nn.utils.clip_grad_norm_(self.actor.parameters(),.5);self.optimizer.step()
            if value_loss is not None:
                self.value_optimizer.zero_grad();value_loss.backward();nn.utils.clip_grad_norm_(self.critic.parameters(),.5);self.value_optimizer.step()
                self.critic_gradient_steps+=1;value_losses.append(float(value_loss.detach()))
            actor_losses.append(float(actor_loss.detach()))
        self.updates.append(dict(version=self.version,samples=len(samples),bootstrap=bootstrap,gamma=self.gamma,
            raw_advantages=raw_adv,targets=targets.tolist(),actor_losses=actor_losses,value_losses=value_losses,replay_error=replay_error,
            critic_kind=self.critic_kind,critic_online_observations=self.critic_online_observations,
            seconds=time.monotonic()-start))
        self.version+=1;self.buffer=[]

    def finish(self):self._update(0.)

    def digest(self):
        return hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in self.actor.state_dict().values())).hexdigest()

    def checkpoint(self):
        return dict(actor=self.actor.state_dict(),critic=self.critic.state_dict(),optimizer=self.optimizer.state_dict(),
            value_optimizer=self.value_optimizer.state_dict() if self.value_optimizer is not None else None,offline_samples=0,offline_updates=0,
            online_transitions=self.total_transitions,online_updates=self.version,state_names=STATE_NAMES,
            initial_digest=self.initial_digest,final_digest=self.digest(),gamma=self.gamma,actor_kind=self.actor_kind,
            learning_enabled=self.learning_enabled,generation_state=self.generation_state,cache_state=self.cache_state,
            critic_kind=self.critic_kind,critic_online_observations=self.critic_online_observations,
            critic_online_fit_seconds=self.critic_online_fit_seconds,critic_gradient_steps=self.critic_gradient_steps)
