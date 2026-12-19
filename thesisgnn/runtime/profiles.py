"""Predeclared controlled CPU-availability traces, separate from steady results.

Only this process's sampling/gather workers are restricted. CPU affinity changes
are actual OS constraints, not simulated rewards or delays. Training and heldout
traces have different phase lengths/orders. No other process/cgroup is changed.
"""


def core_limit(profile, completed, episode=0):
    if profile=='steady': return 14
    if profile=='train-balanced':
        if episode%4<3:return (14,4,8)[episode%4]
        return (14,4,8,14)[(completed//128)%4]
    if profile=='train-mixed':
        if episode%2==0: return 14
        patterns=((14,4,8,14),(4,14,4,8),(8,4,14,4))
        return patterns[(episode//2)%len(patterns)][(completed//128)%4]
    if profile=='heldout': return (8,14,4,14)[(completed//192)%4]
    if profile=='test':
        # Declared before service-policy training completes; new core counts
        # and unequal phase lengths. No policy update may use this trace.
        for end,cores in ((128,10),(352,4),(448,14),(608,6),(760,8)):
            if completed<end:return cores
        return 8
    raise ValueError(profile)
