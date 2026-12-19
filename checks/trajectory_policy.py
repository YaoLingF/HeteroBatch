"""Delayed-return, behavior replay and resource-mask regression (CPU)."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from thesisgnn.scheduling.configuration import action_space,Configuration
from thesisgnn.scheduling.allocation import physical_action_indices,allocation
from thesisgnn.scheduling.trajectory_ppo import TrajectoryPPO,STATE_NAMES,GENERATION_INDICES,generalized_advantages
from thesisgnn.scheduling.adaptive_controls import Controller

torch.set_num_threads(1)
assert allocation(Configuration(sample_cores=14,gather_cores=0),2)==(2,0)
assert allocation(Configuration(),2)==(1,1)
adv,targets=generalized_advantages([0.,0.,2.],[0.,0.,0.],[False,False,True],99.,gamma=1.,lam=.5)
assert adv==targets==[.5,1.,2.]
adv,_=generalized_advantages([0.,0.,2.],[0.,0.,0.],[False,False,True],99.,gamma=0.,lam=.5)
assert adv==[0.,0.,2.]
adv,targets=generalized_advantages([1.,2.],[3.,4.],[False,False],5.,gamma=1.,lam=1.)
assert adv==[5.,3.] and targets==[8.,7.]
actions=action_space('sage','direct');policy=TrajectoryPPO(actions,rollout_windows=4,steps=8)
old=None;priors=[]
for step,cores in enumerate((14,4,2,13,5,3,14,2,8)):
    allowed=physical_action_indices(actions,cores);s=[.1]*(len(STATE_NAMES));s[0]=cores/14.
    action,choice=policy.decide(s,allowed)
    assert action in allowed and all(choice['probabilities'][i]==0 for i in range(len(actions)) if i not in allowed)
    if step<4:
        groups={(a.alpha,a.rho):sum(choice['probabilities'][i] for i,b in enumerate(actions) if (b.alpha,b.rho)==(a.alpha,a.rho)) for a in actions}
        assert all(abs(value-1/9)<1e-6 for value in groups.values());priors.append(len(allowed))
    policy.observe(choice,float(step%3)-.8,terminal=step==8)
    if step==0:old=choice
policy.finish();assert policy.total_transitions==9 and policy.version==3
assert policy.digest()!=policy.initial_digest
assert all(len(u['actor_losses'])==len(u['value_losses'])==8 and u['replay_error']<2e-5 for u in policy.updates)
json.dumps(policy.updates,allow_nan=False)  # the actual experiment ledger is JSON
try:policy.observe(old,0.)
except RuntimeError:pass
else:raise AssertionError('Accepted stale Actor behavior')
controller=Controller('fixed-mixed',actions);allowed=physical_action_indices(actions,2)
index,choice=controller.decide([0.]*len(STATE_NAMES),allowed,2)
assert index in allowed and actions[index].alpha==0 and actions[index].rho==.5
no_gen=TrajectoryPPO(actions,generation_state=False)
_,masked=no_gen.decide([1.]*len(STATE_NAMES),allowed)
assert all(masked['state'][i]==0 for i in GENERATION_INDICES)
no_capacity=TrajectoryPPO(actions,cache_state=False)
_,masked=no_capacity.decide([1.]*len(STATE_NAMES),allowed)
assert all(masked['state'][STATE_NAMES.index(n)]==0 for n in ('feature_capacity_fraction','cache_changed'))
assert masked['state'][STATE_NAMES.index('cold_fraction')]==1.  # feedback remains; this is explicit-capacity ablation
print(json.dumps(dict(status='passed',temporal_gae=True,terminal_mask=True,nonterminal_bootstrap=True,
    physical_mask_prior_group_masses_equal=True,initial_physical_action_counts=priors,
    stale_behavior_rejected=True,actual_gradient_steps=8,online_updates=policy.version,transitions=9,
    nominal_static_configuration_preserved_under_physical_dedup=True,generation_feature_ablation=True),indent=2))
