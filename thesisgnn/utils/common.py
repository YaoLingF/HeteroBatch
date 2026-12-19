"""Shared workload, checkpoint and result contract for all entry points."""
import hashlib
import json
import os
from pathlib import Path
from thesisgnn.paths import ROOT, WEIGHTS, data_root
from thesisgnn.utils.platform import before_import, affinity_main

MODELS = {'sage': 256, 'gcn': 16, 'gat': 64}
DATASETS = ('ogbn-papers100M', 'twitter', 'uk')


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


def seed(value):
    import random
    import numpy as np
    import torch
    import dgl
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    dgl.seed(value)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True


def release_file_cache(dataset, reset_locality=False):
    for path in data_root().glob('*.cache/*.npy'):
        if path.parent.name == dataset + '.cache' and not reset_locality:
            continue
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def make_model(kind, width, classes, dataset):
    from thesisgnn.models.factory import dgl_model, load_canonical_state
    import torch
    checkpoint = WEIGHTS / f'{dataset}-{kind}-i{width}-h{MODELS[kind]}-c{classes}-s0.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Missing canonical initial parameters: {checkpoint}')
    model = dgl_model(kind, width, MODELS[kind], classes)
    load_canonical_state(model, torch.load(checkpoint, map_location='cpu'))
    return model.cuda().train(), checkpoint


def roots_for(data, order_seed=0, max_batches=0, batch_size=1024):
    import torch
    generator = torch.Generator().manual_seed(order_seed)
    roots = data.train[torch.randperm(data.train.numel(), generator=generator)].clone()
    if max_batches:
        roots = roots[:max_batches * batch_size]
    return roots.pin_memory()


def source_hashes():
    files = []
    for directory in ('thesisgnn', 'experiments', 'checks', 'scripts', 'third_party'):
        files += [p for p in (ROOT / directory).rglob('*')
                  if p.is_file() and p.suffix in ('.py', '.cpp', '.cu', '.h', '.pyx', '.pxi')
                  and not {'.ipynb_checkpoints', '__pycache__'}.intersection(p.parts)]
    files += list(ROOT.glob('*.py'))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}
