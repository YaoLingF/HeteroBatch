"""Compile only the selected source closure; cache is separate from source."""
import hashlib
import json
import os
import time
from functools import lru_cache
from thesisgnn.paths import BUILD, KERNELS
from thesisgnn.kernels.source_cache import stage_sources
from thesisgnn.kernels.toolchain import build_context

_LOAD_EVENTS = []


def extension_events():
    """Routine wall times, including any compile/check/import work, not GPU time."""
    return [dict(event) for event in _LOAD_EVENTS]


@lru_cache(maxsize=None)
def extension(kind):
    started = time.monotonic()
    sources = {
        'floyd_sampler': ('floyd_sampler.cpp',),
        'keyed_sampler': ('keyed_sampler.cpp',),
        'supply': ('supply.cpp', 'supply.cu'),
        'cache_cpu': ('cache_native.cpp',),
        'cache_cuda': ('cache.cu',),
        'device_cache': ('device_cache.cu',),
        'attention': ('attention.cpp', 'attention.cu'),
        'attention_normalizer': ('attention_normalizer.cpp', 'attention_normalizer.cu'),
        'fusegnn_normalizer': ('fusegnn_normalizer.cpp', 'fusegnn_normalizer.cu'),
        'derive': ('derive.cpp',),
        'direct_aggregate': ('direct_aggregate.cu',),
        'gather': ('gather.cpp',),
        'audit_fingerprint': ('audit_fingerprint.cu',),
    }[kind]
    from torch.utils.cpp_extension import load
    os.environ.setdefault('MAX_JOBS', '2')
    dependencies = [KERNELS / n for n in sources]
    if kind == 'cache_cpu':
        dependencies.append(KERNELS / 'cache_plan.h')
    if kind == 'fusegnn_normalizer':
        dependencies.append(KERNELS / 'fusegnn_torch_minimal.h')
    inputs = [(p.name, p.read_bytes()) for p in dependencies]
    sampling = kind.endswith('sampler') or kind == 'gather'
    cflags = ('-O3',) + (('-march=native', '-fopenmp') if sampling else ())
    ldflags = ('-fopenmp',) if sampling else ()
    cuda_cflags = ('-O3', '-lineinfo')
    if kind == 'fusegnn_normalizer':
        # Retain the upstream reference's fast-math setting. The experimental
        # qualifier reports its finite-range and numerical limitations.
        cuda_cflags += ('--use_fast_math',)
    with_cuda = any(name.endswith('.cu') for name in sources)
    context = dict(kind=kind, sources=[dict(name=n, sha256=hashlib.sha256(data).hexdigest())
                                     for n, data in inputs],
                   toolchain=build_context(with_cuda, cflags, cuda_cflags, ldflags))
    identity = json.dumps(context, sort_keys=True, separators=(',', ':')).encode()
    digest = hashlib.sha256(identity).hexdigest()
    name = 'thesisgnn_' + kind + '_' + digest[:16]
    # A shared content key alone is insufficient: absolute snapshot paths in
    # Ninja rules change its command even when the source bytes are identical.
    # Use a separate layout so frozen experiments keep their old build folders.
    folder = (BUILD / 'stable-inputs-v2' / name).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    staged = stage_sources(folder / 'sources', inputs)
    metadata = stage_sources(folder, [('build-context.json', identity + b'\n')])
    loaded = time.monotonic()
    module = load(name=name, sources=[str(staged[n]) for n in sources],
                  build_directory=str(folder),
                  extra_cflags=list(cflags), extra_ldflags=list(ldflags),
                  extra_cuda_cflags=list(cuda_cflags), verbose=False)
    ended = time.monotonic()
    _LOAD_EVENTS.append(dict(kind=kind,name=name,build_directory=str(folder),
        build_identity_sha256=digest,build_context_path=str(metadata['build-context.json']),
        dependency_and_staging_seconds=loaded-started,load_seconds=ended-loaded,
        total_seconds=ended-started))
    return module
