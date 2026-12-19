"""Keyed CPU row sampling with a configurable coupling window."""
from thesisgnn.kernels.build import extension as _build


def extension():
    return _build('keyed_sampler')
