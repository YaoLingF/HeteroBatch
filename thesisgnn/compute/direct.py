"""Weight-free first-layer aggregation; no input-feature gradients are required.

GCN changes floating-point operation order and is an opt-in numerical candidate.
Dynamic-cache admission follows aggregation and uses original FP16 sources.
"""
from dataclasses import dataclass

@dataclass
class DirectInputs:
    plan: object
    stage: object
    n_cpu: int

@dataclass
class Preaggregated:
    aggregate: object
    self_features: object
