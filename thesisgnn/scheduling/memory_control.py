"""Exact-resource memory control, not an additional RL contribution.

Use the existing physical LinUCB features/rates. Previously seen resource
contexts retain their posterior while absent; a new context copies the global
posterior using past observations only. This gives the memory control global
transfer as well as exact-context reuse, without profile tables or offline fit.
"""
import math
import numpy as np


class ResourceMemoryUCB:
    def __init__(self):
        self.covariance = self.target = None
        self.observations = 0
        self.banks = {}

    @staticmethod
    def context(state, cores):
        from thesisgnn.scheduling.trajectory_ppo import STATE_NAMES
        capacity = float(state[STATE_NAMES.index('feature_capacity_fraction')])
        if not 2 <= cores <= 14 or not math.isfinite(capacity) or not 0 <= capacity <= 1:
            raise ValueError('Invalid observed resource context')
        # Preserve the observed ratio, without reading a future trace or
        # rounding neighboring resources into the same context.
        return int(cores), capacity.hex()

    def decide(self, state, actions, allowed, cores, cold_draw):
        import torch
        from thesisgnn.scheduling.physical_policy import features
        raw = features(torch.tensor(state,dtype=torch.float32),actions).numpy()[allowed].astype(np.float64)
        candidates = raw / np.linalg.norm(raw,axis=1,keepdims=True)
        if self.covariance is None:
            self.covariance = np.eye(candidates.shape[1])
            self.target = np.zeros(candidates.shape[1])
        key = self.context(state,cores)
        fresh = key not in self.banks
        if fresh:
            self.banks[key] = dict(covariance=self.covariance.copy(),target=self.target.copy(),
                observations=0,transferred_observations=self.observations)
        bank = self.banks[key]
        if not self.observations:
            index = cold_draw(allowed)
        else:
            solved = np.linalg.solve(bank['covariance'],np.column_stack((bank['target'],candidates.T)))
            prediction = candidates @ solved[:,0]
            uncertainty = np.sqrt(np.maximum(0.,(candidates*solved[:,1:].T).sum(axis=1)))
            index = allowed[int(np.argmax(prediction+.25*uncertainty))]
        return index,dict(action=index,features=candidates[allowed.index(index)].tolist(),
            memory_context=list(key),memory_new_context=fresh,
            transferred_observations=bank['transferred_observations'],
            context_observations_before=bank['observations'],global_observations_before=self.observations)

    @staticmethod
    def _update(covariance, target, features, reward):
        covariance *= .98
        covariance.flat[::covariance.shape[0]+1] += .02
        covariance += np.outer(features,features)
        target *= .98
        target += reward*features

    def observe(self, choice, reward):
        if not math.isfinite(reward):
            raise ValueError('Nonfinite memory-control reward')
        bank = self.banks[tuple(choice['memory_context'])]
        features = np.asarray(choice['features'])
        self._update(bank['covariance'],bank['target'],features,reward)
        bank['observations'] += 1
        self._update(self.covariance,self.target,features,reward)
        self.observations += 1
