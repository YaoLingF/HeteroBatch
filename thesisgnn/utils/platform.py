"""Relocatable CUDA lookup and logical CPU mapping for the new entry point."""
import ctypes
import ctypes.util
import json
import os
from pathlib import Path
import shutil

from thesisgnn.paths import cuda_candidates

def load_cudart():
    candidates=[p/'lib64/libcudart.so' for p in cuda_candidates()]
    if os.environ.get('CUDA_HOME'):candidates.append(Path(os.environ['CUDA_HOME'])/'lib64/libcudart.so')
    candidates.extend(['/usr/local/cuda/lib64/libcudart.so',ctypes.util.find_library('cudart'),
                       'libcudart.so.11.0','libcudart.so'])
    errors=[]
    for name in candidates:
        if not name:continue
        try:return ctypes.CDLL(str(name))
        except OSError as e:errors.append(str(e))
    raise RuntimeError('Cannot locate CUDA runtime. Set CUDA_HOME/LD_LIBRARY_PATH: '+'; '.join(errors))

def cpu_ids():
    return tuple(map(int,os.environ['GNN_CPU_IDS'].split(',')))

def before_import():
    os.environ.update(DGLBACKEND='pytorch',OMP_WAIT_POLICY='PASSIVE',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    allowed=sorted(os.sched_getaffinity(0))
    requested=os.environ.get('GNN_CPU_IDS')
    cpus=tuple(map(int,requested.split(','))) if requested else tuple(allowed[:16])
    if len(cpus)!=16 or len(set(cpus))!=16 or not set(cpus)<=set(allowed):
        raise RuntimeError('This benchmark needs 16 available CPUs; GNN_CPU_IDS may map any 16 allowed IDs')
    os.environ['GNN_CPU_IDS']=','.join(map(str,cpus))
    os.sched_setaffinity(0,cpus[:15])
    if not os.environ.get('CUDA_HOME'):
        local=next((p for p in cuda_candidates() if (p/'bin/nvcc').exists()), None)
        nvcc=shutil.which('nvcc')
        if local is not None:os.environ['CUDA_HOME']=str(local)
        elif nvcc:os.environ['CUDA_HOME']=str(Path(nvcc).resolve().parents[1])

def affinity_main():
    cpus=cpu_ids()
    for tid in map(int,os.listdir('/proc/self/task')):
        try:os.sched_setaffinity(tid,cpus[:15])
        except ProcessLookupError:pass
    os.sched_setaffinity(0,{cpus[15]})
