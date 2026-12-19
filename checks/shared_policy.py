"""CPU checks for live placement masks, neutral route priors and PPO replay."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from thesisgnn.scheduling.configuration import Configuration,shared_action_space
from thesisgnn.scheduling.shared_allocation import physical_action_indices,physical_key
from thesisgnn.scheduling.trajectory_ppo import TrajectoryPPO,STATE_NAMES
from thesisgnn.scheduling.adaptive_controls import Controller


torch.set_num_threads(1)
actions=shared_action_space();assert len(actions)==60
assert len({(c.alpha,c.rho) for c in actions})==15
initial=torch.get_rng_state().clone()
policy=TrajectoryPPO(actions,rollout_windows=4,steps=8)
assert torch.equal(initial,torch.get_rng_state())
counts=[]
for cores in (2,3,4,8,14):
    for cpu,gather in ((False,False),(True,False),(False,True),(True,True)):
        allowed=physical_action_indices(actions,cores,cpu,gather)
        state=[0.]*len(STATE_NAMES);state[0]=cores/14.
        state[STATE_NAMES.index('pending_cpu_fraction')]=float(cpu)
        state[STATE_NAMES.index('pending_rho')]=float(gather)
        choice=policy.decide(state,allowed)[1]
        groups={(a.alpha,a.rho):sum(choice['probabilities'][i] for i,b in enumerate(actions)
            if (b.alpha,b.rho)==(a.alpha,a.rho)) for a in actions}
        assert max(abs(value-1/15) for value in groups.values())<1e-6
        assert all(choice['probabilities'][i]==0 for i in range(60) if i not in allowed)
        keys=[physical_key(actions[i],cores,cpu,gather) for i in allowed]
        assert len(set(keys))==len(allowed)
        gpu_quotas=[i for i in allowed if actions[i].alpha==1 and actions[i].rho==0]
        assert len(gpu_quotas)>1 if cpu or gather else len(gpu_quotas)==1
        for kind in ('fixed-cpu','fixed-gpu','fixed-cpu-shared','fixed-quarter-shared',
                     'fixed-half-shared','fixed-mixed','threshold','threshold-shared'):
            controller=Controller(kind,actions);index,detail=controller.decide(state,allowed,cores)
            assert index in allowed
            assert physical_key(actions[index],cores,cpu,gather)==physical_key(Configuration(**detail['requested']),cores,cpu,gather)
        counts.append(dict(cores=cores,pending_cpu=cpu,pending_gather=gather,physical_actions=len(allowed)))
for step in range(9):
    cores=(2,14,4)[step%3];allowed=physical_action_indices(actions,cores,True,True)
    state=[.2]*len(STATE_NAMES);state[0]=cores/14.
    _,choice=policy.decide(state,allowed);policy.observe(choice,(-.4,.7,-.1)[step%3],terminal=step==8)
policy.finish()
assert policy.total_transitions==9 and policy.version==3
assert policy.digest()!=policy.initial_digest
assert all(u['replay_error']<2e-5 and len(u['actor_losses'])==8 for u in policy.updates)
assert policy.actor.factor_sizes==(5,3,4)
assert policy.actor.residual.out_features==60
print(json.dumps(dict(status='passed',nominal_actions=60,conditional_quota_normalization=True,
    neutral_route_mass=1/15,quota_choice_preserved_for_old_work=True,policy_rng_isolated=True,
    behavior_replay=True,actual_gradient_steps=8,physical_counts=counts),indent=2))
