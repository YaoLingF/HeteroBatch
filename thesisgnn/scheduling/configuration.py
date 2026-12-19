"""Only configurations with distinct execution effects are exposed."""
from dataclasses import dataclass, asdict
from itertools import product


@dataclass(frozen=True)
class Configuration:
    alpha: float = 0.
    rho: float = 0.
    sample_cores: int = 12
    gather_cores: int = 2
    derive: str = 'gpu'

    @property
    def route(self):
        return int(self.alpha * 4) * 3 + int(self.rho * 2)

    def record(self):
        return asdict(self)


def action_space(kind, backend):
    uses_derived = (kind in ('sage', 'gcn') and backend in ('fast', 'sparse')) or (kind == 'gcn' and backend == 'direct')
    derive = ('cpu', 'gpu') if uses_derived else ('gpu',)
    return tuple(Configuration(a, r, s, g, d) for a, r, (s, g), d in
                 product((0., .5, 1.), (0., .5, 1.), ((12, 2), (10, 4), (8, 6)), derive)
                 if not (a == 1. and r == 0. and (s, g) != (12, 2)))


def shared_action_space():
    """Five sampling fractions and four CPU placements, with GPU derivation.

    14:0 means no *dedicated* gather CPUs: the two gather roots remain live
    on the whole helper CPU set. It is valid for positive rho and for older
    gather work. Pure-GPU choices retain quota variants because old CPU work
    can still be in flight when a new route is chosen.
    """
    return tuple(Configuration(a, r, s, g) for a, r, (s, g) in product(
        (0., .25, .5, .75, 1.), (0., .5, 1.), ((12, 2), (10, 4), (8, 6), (14, 0))))
