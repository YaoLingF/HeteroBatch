"""Live dedicated/shared CPU placement on the common adaptive runtime.

Shared placement keeps all sampling and gather workers alive on at most C
helper CPUs. A quota change affects old workers immediately, without changing
any task's route, roots, rho or generation and without draining the pipeline.
The native gather child workers inherit the root's current affinity on each
call (gather.cpp); shared mode uses one native worker per gather root.
"""
import os
import time

from thesisgnn.runtime.adaptive import Runtime as Previous
from thesisgnn.scheduling.shared_allocation import physical_action_indices
from thesisgnn.utils.platform import cpu_ids


class Runtime(Previous):
    def allowed_actions(self, actions, cores):
        with self.cv:
            pending = list(self.inflight.values())
            cpu = any(t.mode == 'cpu' for t in pending)
            gather = any(t.rho > 0 for t in pending)
        return physical_action_indices(actions, cores, cpu, gather, self.sample_workers)

    def _set_cores(self, limit):
        if self.configuration.gather_cores:
            return super()._set_cores(limit)
        if not 2 <= limit <= 14:
            raise ValueError('Shared placement needs2..14 helper CPUs')
        mapping = cpu_ids()
        with self.cv:
            deadline = time.monotonic() + 10
            while len(self.helper_tids) < self.sample_workers + 2:
                if self.error:
                    raise RuntimeError(self.error[1]) from self.error[0]
                if time.monotonic() > deadline:
                    raise TimeoutError('Worker initialization')
                self.cv.wait(.01)
            pending = list(self.inflight.values())
            for logical, tid in self.helper_tids.items():
                allowed = {mapping[logical % limit]} if logical < 12 else set(mapping[:limit])
                os.sched_setaffinity(tid, allowed)
            if not hasattr(self, 'shared_transitions'):
                self.shared_transitions = []
            self.shared_transitions.append(dict(monotonic=time.monotonic(), cores=limit,
                inflight=len(pending), old_cpu_tasks=sum(t.mode == 'cpu' for t in pending),
                old_positive_rho_tasks=sum(t.rho > 0 for t in pending),
                configuration=self.configuration.record()))
        self.actual_sample_cores, self.actual_gather_cores = limit, 0
        self.available_cpu_cores = limit
