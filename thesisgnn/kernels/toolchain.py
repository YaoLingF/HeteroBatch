"""Describe the actual Linux JIT commands, separately from source locations.

Torch's CUDA version is its own build marker. It need not be the version of
the nvcc selected by cpp_extension. Keep both, plus effective arch/ABI paths,
so switching an installed toolkit cannot reuse and rewrite the same cache.
"""
import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sysconfig
from functools import lru_cache


def _path(value):
    return dict(command_path=str(value), resolved=str(Path(value).resolve()))


@lru_cache(maxsize=None)
def _compiler(arguments):
    executable = shutil.which(arguments[0])
    if executable is None:
        raise FileNotFoundError('Compiler not found: ' + arguments[0])
    version = subprocess.run([*arguments, '--version'], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=10)
    return dict(command=list(arguments), executable=_path(executable),
                version=version.stdout.strip())


@lru_cache(maxsize=None)
def build_context(with_cuda, cflags, cuda_cflags, ldflags):
    """Fingerprint configured inputs; call before load, under the job lease.

    JIT build configuration is fixed for the life of an importing process,
    matching cpp_extension's module-level CUDA_HOME. New configurations use
    fresh interpreters. Source-snapshot paths and build-root paths are absent.
    """
    import torch
    from torch.utils import cpp_extension as cpp
    if cpp.IS_WINDOWS or cpp.IS_HIP_EXTENSION:
        raise RuntimeError('This cache identity currently supports Linux CUDA/C++ JIT builds')
    context = dict(schema='thesisgnn-linux-jit-context-v1',
        torch=dict(version=torch.__version__, compiled_cuda=torch.version.cuda,
                   git_version=torch.version.git_version),
        cpp_extension_sha256=hashlib.sha256(Path(cpp.__file__).read_bytes()).hexdigest(),
        compiler=_compiler(tuple(shlex.split(os.environ.get('CXX', 'c++')))),
        includes=[_path(p) for p in cpp.include_paths(cuda=with_cuda)],
        libraries=[_path(p) for p in cpp.library_paths(cuda=with_cuda)],
        python=dict(include=_path(sysconfig.get_path('include', scheme='posix_prefix')),
                    soabi=sysconfig.get_config_var('SOABI')),
        abi=dict(cxx11=bool(torch._C._GLIBCXX_USE_CXX11_ABI),
                 pybind11={key: getattr(torch._C, '_PYBIND11_' + key)
                           for key in ('COMPILER_TYPE', 'STDLIB', 'BUILD_ABI')}),
        flags=dict(cflags=list(cflags), cuda_cflags=list(cuda_cflags) if with_cuda else [],
                   ldflags=list(ldflags)),
        compiler_environment={key: os.environ.get(key) for key in
            ('CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH', 'LIBRARY_PATH',
             'LD_LIBRARY_PATH', 'GCC_EXEC_PREFIX', 'COMPILER_PATH', 'SOURCE_DATE_EPOCH')})
    if '-march=native' in cflags:
        info = Path('/proc/cpuinfo')
        first = info.read_text().split('\n\n', 1)[0] if info.is_file() else ''
        context['native_cpu'] = dict(machine=platform.machine(), fields={
            key.strip(): value.strip() for line in first.splitlines() if ':' in line
            for key, value in [line.split(':', 1)]
            if key.strip() in ('vendor_id', 'cpu family', 'model', 'model name', 'flags')})
    if with_cuda:
        if cpp.CUDA_HOME is None:
            raise RuntimeError('cpp_extension has no CUDA_HOME for this CUDA build')
        # Torch 2.0.1 load writes exactly CUDA_HOME/bin/nvcc into Ninja.
        context['cuda'] = dict(home=_path(cpp.CUDA_HOME),
            nvcc=_compiler((str(Path(cpp.CUDA_HOME) / 'bin/nvcc'),)),
            arch_flags=cpp._get_cuda_arch_flags(),
            host_compiler=_compiler(tuple(shlex.split(os.environ['CC'])))
                if os.environ.get('CC') else None,
            environment={key: os.environ.get(key) for key in
                ('CC', 'CUDAHOSTCXX', 'NVCC_CCBIN', 'NVCC_PREPEND_FLAGS',
                 'NVCC_APPEND_FLAGS', 'TORCH_CUDA_ARCH_LIST')})
    return context
