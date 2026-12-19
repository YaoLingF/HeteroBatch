"""Runtime routes: GPU sampling fraction and CPU cold-feature fraction."""
ACTIONS = tuple((alpha, rho) for alpha in (0., .25, .5, .75, 1.) for rho in (0., .5, 1.))
GPU_ONLY = ACTIONS.index((1., 0.))
from thesisgnn.utils.common import source_hashes
