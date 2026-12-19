"""Read-only prepared graphs and one shared feature-supply policy."""
import ctypes
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import dgl

from thesisgnn.paths import data_root


class HostRegistration:
    """Own read-only CUDA registrations; no writable mmap or dataset copy."""
    def __init__(self, tensors, graph=None):
        self.tensors, self.graph, self.pointers = tensors, graph, []
        from thesisgnn.utils.platform import load_cudart
        self.lib = load_cudart()
        self.lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        self.lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
        self.lib.cudaGetErrorString.restype = ctypes.c_char_p
        self.closed = False
        try:
            for tensor in tensors:
                pointer = tensor.data_ptr()
                code = self.lib.cudaHostRegister(pointer, tensor.numel() * tensor.element_size(), 10)
                self.check(code)
                self.pointers.append(pointer)
            if graph is not None:
                # DGL recognizes external pinning; this object remains its owner.
                graph.pin_memory_()
                assert graph.is_pinned()
        except BaseException:
            self.close()
            raise

    def check(self, code):
        if code:
            raise RuntimeError(self.lib.cudaGetErrorString(code).decode())

    def close(self):
        if self.closed:
            return
        torch.cuda.synchronize()
        for pointer in self.pointers:
            self.check(self.lib.cudaHostUnregister(pointer))
        self.pointers.clear()
        if self.graph is not None:
            # Official DGL refuses to unpin storage owned by an external registrar.
            # Unregister it first, then clear DGL's cached pinned flag.
            self.graph.unpin_memory_()
            assert not self.graph.is_pinned()
        self.closed = True


class Dataset:
    def __init__(self, name):
        self.path = data_root() / (name + '.cache')
        self.metadata = json.loads((self.path / 'dataset.json').read_text())
        self.arrays = {k: np.load(self.path / (k + '.npy'), mmap_mode='r')
                       for k in ('rowptr', 'col', 'x', 'y', 'nfeat_counts', 'train_idx')}
        # Every consumer is read-only; torch warns because NumPy encodes that policy.
        self.row, self.col, self.x, self.y = [torch.from_numpy(self.arrays[k])
                                           for k in ('rowptr', 'col', 'x', 'y')]
        self.train = torch.from_numpy(self.arrays['train_idx'].copy())
        self.n, self.width = self.x.shape
        self.classes = self.metadata['features']['num_classes']
        assert self.x.dtype == torch.float16 and self.row.dtype == self.col.dtype == torch.int64
        assert self.row.numel() == self.n + 1 and int(self.row[-1]) == self.col.numel()
        assert int(self.row[0]) == 0 and self.y.numel() == self.n
        self.graph = dgl.graph(('csc', (self.row, self.col, torch.empty(0, dtype=torch.int64))),
                               num_nodes=self.n).formats('csc')
        self.owners = []

    def prefault(self):
        started = time.perf_counter()
        for name in ('rowptr', 'col', 'x', 'y'):
            array = self.arrays[name].reshape(-1)
            stride = max(1, 4096 // array.itemsize)
            for begin in range(0, array.size, 16 * 1024**2):
                np.sum(array[begin:begin + 16 * 1024**2:stride], dtype=np.float64)
        return time.perf_counter() - started

    def register(self):
        self.owners.append(HostRegistration([self.row, self.col], self.graph))
        self.owners.append(HostRegistration([self.x]))

    def close(self):
        for owner in reversed(self.owners):
            owner.close()

    def identity(self):
        return {k: dict(shape=list(a.shape), dtype=str(a.dtype),
                        bytes=int(a.nbytes), mtime_ns=(self.path / (k + '.npy')).stat().st_mtime_ns)
                for k, a in self.arrays.items()}


class FeatureStore:
    """Same FP16 frequency hotset, UVA misses and FP32 model input for both samplers."""
    def __init__(self, data, gib):
        started = time.perf_counter()
        rows = min(data.n, int(gib * 1024**3) // (data.width * 2))
        order = np.argsort(-data.arrays['nfeat_counts'], kind='stable')[:rows].copy()
        self.hotset_sha256 = hashlib.sha256(order.tobytes()).hexdigest()
        mapping = torch.full((data.n,), -1, dtype=torch.int32)
        mapping[torch.from_numpy(order)] = torch.arange(rows, dtype=torch.int32)
        self.mapping = mapping.cuda()
        self.cached = torch.empty((rows, data.width), dtype=torch.float16, device='cuda')
        for start in range(0, rows, 131072):
            end = min(rows, start + 131072)
            values = torch.from_numpy(data.arrays['x'][order[start:end]])
            self.cached[start:end].copy_(values)
        self.labels = data.y.reshape(-1).cuda()
        self.raw = data.x
        self.description = dict(rows=rows, value_bytes=rows * data.width * 2,
                                requested_gib=gib, map_bytes=data.n * 4,
                                label_bytes=data.y.numel() * data.y.element_size(),
                                hotset_sha256=self.hotset_sha256,
                                build_seconds=time.perf_counter() - started,
                                policy='stable frequency hotset; shared GPU gather; FP16 stored/FP32 model')

    def fetch(self, ids, roots):
        slots = self.mapping[ids].long()
        hot = slots >= 0
        cold_ids = ids[~hot]
        output = torch.empty((ids.numel(), self.raw.shape[1]), dtype=torch.float32, device='cuda')
        output[hot] = self.cached[slots[hot]].float()
        if cold_ids.numel():
            output[~hot] = dgl.utils.gather_pinned_tensor_rows(self.raw, cold_ids).float()
        return output, self.labels[roots], cold_ids.numel()


def release_other_file_cache(dataset):
    """Advisory release prepared files to control next prefault's NUMA placement.

    Called under the project resource lock before mapping data. This changes only
    page-cache residency, never file contents, and avoids global drop_caches.
    """
    for path in (data_root()).glob('*.cache/*.npy'):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
