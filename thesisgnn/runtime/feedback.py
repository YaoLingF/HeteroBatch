"""Identical ordered execution for every controller, with richer service feedback."""
import random
from thesisgnn.runtime.queue import Runtime as Previous

EXTRA = ('cpu_wall_capacity_ms', 'host_wait_fraction', 'last_gpu_fraction',
         'last_cost_ms', 'dispatch_backlog', 'sample_service_age')


def cores(profile, completed, episode=0):
    if profile == 'credit-group':
        group = episode // 4
        phase = group % 8
        if phase < 6:
            return (14, 2, 4, 8, 3, 6)[phase]
        block = completed // (128 if phase == 6 else 256)
        return random.Random(83271 + group * 7919 + block * 104729).choice((2,3,4,6,8,10,14))
    if profile.startswith('cores-'):
        return int(profile.split('-')[1])
    if profile == 'credit-train':
        # Controlled OS-affinity workload, not a simulated delay or reward.
        rng = random.Random(73091 + episode * 7919)
        if episode % 4 == 0:
            return 14
        if episode % 4 == 1:
            return rng.choice((2, 3, 4, 6, 8, 10))
        phase = completed // (128 if episode % 4 == 2 else 256)
        return random.Random(73091 + episode * 7919 + phase * 104729).choice((2, 3, 4, 6, 8, 10, 14))
    if profile == 'credit-dev':
        return (4, 10, 2, 8, 14, 6)[(completed // 128) % 6]
    # New held-out profiles: never used by learning or development selection.
    if profile == 'credit-test-a':
        return (7, 3, 3, 12, 5, 14)[(completed // 128) % 6]
    if profile == 'credit-test-b':
        return (2, 9, 5, 5, 14, 3)[(completed // 128) % 6]
    return None


class Runtime(Previous):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state_names = tuple(self.state_names) + EXTRA
        self.service_age = 0
        self.sampling_epoch_override = None

    def _dispatch(self, index, roots, action, generation, epoch):
        sampled_epoch = epoch if self.sampling_epoch_override is None else self.sampling_epoch_override
        return super()._dispatch(index, roots, action, generation, sampled_epoch)

    def observation(self, previous, records):
        last_cores = self.previous_cores
        state, detail = super().observation(previous, records)
        v = detail['values']
        cpu = [r for r in records if r['mode'] == 'cpu']
        gpu = [r for r in records if r['mode'] == 'gpu']
        self.service_age = 0 if gpu else min(16, self.service_age + 1)
        # Wall/thread ratio distinguishes preemption and memory contention;
        # these values only use already completed work, never future phases.
        wall = sum(r.get('cpu_sample_ms', 0.) for r in cpu) / max(1, len(cpu))
        additions = dict(
            cpu_wall_capacity_ms=(wall / self.sample_workers *
                                  min(self.sample_workers, last_cores) /
                                  min(self.sample_workers, self.available_cpu_cores)) / 100.,
            host_wait_fraction=min(4., sum(r.get('host_input_wait_ms', 0.) for r in records) /
                                   max(1e-6, len(records) * self.ema.get('last_batch_seconds', 1.) * 1000)),
            last_gpu_fraction=len(gpu) / max(1, len(records)),
            last_cost_ms=self.ema.get('last_batch_seconds', 0.) * 10.,
            dispatch_backlog=len(self.inflight) / 32.,
            sample_service_age=self.service_age / 16.)
        ix = {n: i for i, n in enumerate(self.state_names)}
        for n, x in additions.items():
            state[ix[n]] = x
        v.update(additions)
        return state, detail

    def run_epoch(self, *args, **kwargs):
        import thesisgnn.runtime.base as module
        old = module.core_limit
        def limit(profile, completed, episode=0):
            n = cores(profile, completed, episode)
            return old(profile, completed, episode) if n is None else n
        module.core_limit = limit
        episode = args[3] if len(args) > 3 else kwargs['epoch']
        self.sampling_epoch_override = episode // 4 if kwargs.get('resource_profile') == 'credit-group' else None
        try:
            row = super().run_epoch(*args, **kwargs)
            for window in row['windows']:
                window['workload_group'] = self.sampling_epoch_override
            return row
        finally:
            module.core_limit = old
            self.sampling_epoch_override = None
