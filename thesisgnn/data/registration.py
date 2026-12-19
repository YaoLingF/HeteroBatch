"""Single-owner read-only CUDA registration for immutable file-backed CSC.

The graph still calls DGL's pin API to set its internal pinned flag. DGL sees
the externally registered host pointers and skips a second registration. Normal
unregistration is owned by graph.unpin_memory_(), with a checked rescue path
only for a failed or partial construction. No installed DGL code is patched.
"""
import ctypes
import time

import torch


class PointerAttributes(ctypes.Structure):
    _fields_ = [('type', ctypes.c_int), ('device', ctypes.c_int),
                ('devicePointer', ctypes.c_void_p), ('hostPointer', ctypes.c_void_p)]


class Runtime:
    def __init__(self):
        if not torch.version.cuda or int(torch.version.cuda.split('.')[0]) < 11:
            raise RuntimeError('Read-only graph registration requires CUDA 11 or newer')
        major = int(torch.version.cuda.split('.')[0])
        library = 'libcudart.so.11.0' if major == 11 else f'libcudart.so.{major}'
        from thesisgnn.utils.platform import load_cudart
        self.lib = load_cudart()
        for name, arguments in (
            ('cudaHostRegister', [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]),
            ('cudaHostUnregister', [ctypes.c_void_p]),
            ('cudaPointerGetAttributes', [ctypes.POINTER(PointerAttributes), ctypes.c_void_p]),
            ('cudaDeviceGetAttribute', [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]),
        ):
            function = getattr(self.lib, name)
            function.argtypes, function.restype = arguments, ctypes.c_int
        self.lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.lib.cudaGetErrorString.restype = ctypes.c_char_p
        self.lib.cudaGetLastError.restype = ctypes.c_int

    def check(self, code):
        if code:
            message = self.lib.cudaGetErrorString(code).decode()
            self.lib.cudaGetLastError()
            raise RuntimeError(f'CUDA registration error {code}: {message}')

    def host_registered(self, pointer):
        attributes = PointerAttributes()
        code = self.lib.cudaPointerGetAttributes(ctypes.byref(attributes), pointer)
        if code == 1:  # Older runtimes use InvalidValue for an unregistered host pointer.
            self.lib.cudaGetLastError()
            return False
        self.check(code)
        return attributes.type == 1


def _check_cpu_storage(tensor):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError('Expected a torch.Tensor for read-only host registration')
    if tensor.device.type != 'cpu' or not tensor.is_contiguous() or not tensor.numel():
        raise ValueError('Read-only registration requires nonempty contiguous CPU storage')


def register_tensor_readonly(tensor):
    """Register immutable CPU storage; transfer cleanup to a new UnifiedTensor.

    This function creates no lifetime owner. The caller must immediately create
    the sole DGL UnifiedTensor owner, or use unregister_tensor_if_registered on
    construction failure. No default/writable registration fallback is allowed.
    """
    _check_cpu_storage(tensor)
    runtime = Runtime()
    pointer = tensor.data_ptr()
    if runtime.host_registered(pointer):
        raise ValueError('CPU storage already belongs to another CUDA pin owner')
    device = torch.cuda.current_device()
    supported = ctypes.c_int()
    runtime.check(runtime.lib.cudaDeviceGetAttribute(ctypes.byref(supported), 113, device))
    if not supported.value:
        raise RuntimeError('Device does not support read-only host registration')
    size = tensor.numel() * tensor.element_size()
    started = time.perf_counter()
    runtime.check(runtime.lib.cudaHostRegister(pointer, size, 0x08 | 0x02))
    return dict(policy='readonly_external_tensor_to_unified_owner_v1', requested_flags=10,
                readonly_supported=True, device_index=int(device), bytes=int(size),
                shape=list(tensor.shape), dtype=str(tensor.dtype),
                seconds=time.perf_counter() - started, cleanup_owner='DGL UnifiedTensor.__del__')


def unregister_tensor_if_registered(tensor):
    """Construction-failure rescue only; normal cleanup belongs to UnifiedTensor."""
    _check_cpu_storage(tensor)
    runtime = Runtime()
    pointer = tensor.data_ptr()
    if not runtime.host_registered(pointer):
        return False  # A partial UnifiedTensor destructor may already have released it.
    runtime.check(runtime.lib.cudaHostUnregister(pointer))
    return True


class GraphPinOwner:
    def __init__(self, graph):
        self.graph, self.buffers, self.registered = graph, [], []
        self.runtime, self.closed = Runtime(), False
        if graph.is_pinned():
            raise ValueError('Graph already has a pin owner')
        row, col, _ = graph.adj_sparse('csc')
        self.buffers = [row, col]
        if any(t.device.type != 'cpu' or not t.is_contiguous() or not t.numel() for t in self.buffers):
            raise ValueError('Expected nonempty contiguous CPU CSC storage')
        if any(self.runtime.host_registered(t.data_ptr()) for t in self.buffers):
            raise ValueError('CSC storage already belongs to another CUDA pin owner')
        supported = ctypes.c_int()
        self.runtime.check(self.runtime.lib.cudaDeviceGetAttribute(
            ctypes.byref(supported), 113, torch.cuda.current_device()))
        if not supported.value:
            raise RuntimeError('Device does not support read-only host registration')
        started = time.perf_counter()
        try:
            for tensor in self.buffers:
                pointer = tensor.data_ptr()
                self.runtime.check(self.runtime.lib.cudaHostRegister(
                    pointer, tensor.numel() * tensor.element_size(), 0x08 | 0x02))
                self.registered.append(pointer)
            graph.pin_memory_()
            if not graph.is_pinned():
                raise RuntimeError('DGL did not mark the externally registered CSC as pinned')
            self.provenance = dict(policy='readonly_external_csc_single_owner_v1',
                                   requested_flags=10, readonly_supported=True,
                                   bytes=sum(t.numel() * t.element_size() for t in self.buffers),
                                   seconds=time.perf_counter() - started,
                                   cleanup_owner='DGL graph.unpin_memory_')
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.closed:
            return
        torch.cuda.synchronize()
        if self.graph.is_pinned():
            self.graph.unpin_memory_()
        for pointer in self.registered:
            if self.runtime.host_registered(pointer):
                self.runtime.check(self.runtime.lib.cudaHostUnregister(pointer))
        self.closed = True


def pin_graph_readonly(graph, hybrid=None):
    """Pin immutable CSC; ``hybrid`` is accepted for prototype caller compatibility."""
    return GraphPinOwner(graph)
