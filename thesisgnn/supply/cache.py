"""Equal-budget static + bounded dynamic feature rows; shared exact raw values."""
from pathlib import Path
import hashlib
import os
import time
import numpy as np
import torch



def configure_reservation(features,dynamic_mib):
    """Change the partition at a drained experiment boundary; total bytes fixed."""
    if not hasattr(features,'reservation_ids'):
        rows=int(256*2**20)//(features.raw.shape[1]*2)//4*4
        base=features.cached.shape[0]-rows
        if base <= 0:
            raise ValueError('Feature cache must exceed the 256 MiB dynamic reservation')
        selected=(features.cpu_mapping>=base).nonzero().flatten()
        slots=features.cpu_mapping[selected].long()
        features.reservation_ids=selected[slots.argsort()].contiguous()
        features.reservation_base=base
    ids=features.reservation_ids;base=features.reservation_base
    if dynamic_mib not in (0,256):raise ValueError('This frozen pilot compares 0 and 256 MiB')
    if dynamic_mib:
        features.cpu_mapping[ids]=-1;features.mapping[ids.cuda()]=-1
        features.static_rows=base;features.dynamic_rows=ids.numel()
    else:
        for begin in range(0,ids.numel(),131072):
            selected=ids[begin:begin+131072]
            features.cached[base+begin:base+begin+selected.numel()].copy_(features.raw[selected])
        positions=torch.arange(base,base+ids.numel(),dtype=torch.int32)
        features.cpu_mapping[ids]=positions;features.mapping[ids.cuda()]=positions.cuda()
        features.static_rows=features.cached.shape[0];features.dynamic_rows=0
    torch.cuda.synchronize()
    return dict(static_rows=int(features.static_rows),dynamic_rows=int(features.dynamic_rows),
                dynamic_bytes=int(features.dynamic_rows*features.raw.shape[1]*2),
                persistent_reservation_id_bytes=int(ids.numel()*8))

def extension(kind):
    from thesisgnn.kernels.build import extension as build
    return build('cache_cpu' if kind == 'cpu' else 'cache_cuda')
