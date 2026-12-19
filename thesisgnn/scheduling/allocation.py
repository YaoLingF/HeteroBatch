"""Map nominal quotas to distinct executable allocations at the current cores."""


def allocation(configuration, cores):
    if not 2<=cores<=14:raise ValueError('Need 2..14 helper CPUs')
    if configuration.gather_cores==0:return cores,0
    gather=max(1,min(cores-1,round(cores*configuration.gather_cores/14)))
    return cores-gather,gather


def physical_key(c,cores):
    return c.alpha,c.rho,None if c.alpha==1 and c.rho==0 else allocation(c,cores),c.derive


def physical_action_indices(actions,cores):
    seen=set();indices=[]
    for i,c in enumerate(actions):
        key=physical_key(c,cores)
        if key not in seen:seen.add(key);indices.append(i)
    return indices
