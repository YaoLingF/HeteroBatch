"""Export-local modules and externally shared resources.

Explicit THESISGNN_* environment settings always take precedence.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'thesisgnn'
KERNELS = PACKAGE / 'kernels'
def _workspace():
    explicit = os.environ.get('THESISGNN_WORKSPACE_ROOT')
    if explicit:
        return Path(explicit).expanduser().resolve()
    for candidate in (ROOT, *ROOT.parents):
        if (candidate / 'envs/morph/bin/python').is_file():
            return candidate
    return ROOT.parent


def _resources():
    explicit = os.environ.get('THESISGNN_RESOURCE_ROOT')
    if explicit:
        return Path(explicit).expanduser().resolve()
    for candidate in (ROOT, *ROOT.parents):
        if (candidate / 'checkpoints/initial').is_dir():
            return candidate
    return ROOT


WORKSPACE = _workspace()
RESOURCES = _resources()
BUILD = Path(os.environ.get('THESISGNN_BUILD_ROOT', RESOURCES / '.cache/build')).resolve()
WEIGHTS = Path(os.environ.get('THESISGNN_WEIGHTS_ROOT', RESOURCES / 'checkpoints/initial')).resolve()


def data_root():
    explicit = os.environ.get('THESISGNN_DATA_ROOT')
    if explicit:
        return Path(explicit).expanduser().resolve()
    local = ROOT / 'data/prepared'
    sibling = WORKSPACE / 'datasets/prepared'
    return local if local.exists() or not sibling.exists() else sibling


def lock_state():
    explicit = os.environ.get('THESISGNN_LOCK_DIR')
    if explicit:
        return Path(explicit).expanduser().resolve()
    # Cooperate with experiments in the original workspace when it is present.
    sibling = WORKSPACE / 'state'
    return sibling if (sibling / 'training-resources.lock').exists() else RESOURCES / '.cache/state'


def cuda_candidates():
    explicit = os.environ.get('CUDA_HOME')
    return ([Path(explicit)] if explicit else []) + [
        Path('/usr/local/cuda'), WORKSPACE / 'external/cuda-11.8-complete']
