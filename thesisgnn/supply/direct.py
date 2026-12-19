"""Final-buffer writes from static cache, UVA and CPU DMA paths."""
from thesisgnn.kernels.build import extension as _build


def extension():
    return _build('supply')
