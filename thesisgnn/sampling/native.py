"""Floyd CPU sampling and pinned gather."""
from thesisgnn.kernels.build import extension as _build


def extension():
    return _build('floyd_sampler')
