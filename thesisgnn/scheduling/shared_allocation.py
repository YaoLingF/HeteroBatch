"""Deduplicate actual CPU placements without forgetting old pipeline work."""
from thesisgnn.scheduling.allocation import allocation


def physical_key(configuration, cores, pending_cpu=False, pending_gather=False, workers=12):
    ns, ng = allocation(configuration, cores)
    # Logical IDs suffice: the platform CPU mapping is injective. At14 helpers
    # the sampler still has12 workers; no14-worker optimum is implied.
    sample = tuple(i % ns for i in range(workers)) if configuration.alpha < 1 or pending_cpu else None
    gather = ((tuple(range(ns, cores)) if ng else tuple(range(cores))), max(1, ng // 2)) \
        if configuration.rho > 0 or pending_gather else None
    return configuration.alpha, configuration.rho, sample, gather, configuration.derive


def physical_action_indices(actions, cores, pending_cpu=False, pending_gather=False, workers=12):
    seen = set(); indices = []
    for i, c in enumerate(actions):
        key = physical_key(c, cores, pending_cpu, pending_gather, workers)
        if key not in seen:
            seen.add(key); indices.append(i)
    return indices
