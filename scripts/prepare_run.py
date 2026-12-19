"""Check a local graph cache, write resource traces and optionally seed checkpoints."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.joint_protocol import cache_spec
from thesisgnn.paths import WEIGHTS, data_root
from thesisgnn.utils.common import DATASETS, MODELS


def inspect(path):
    def read(name):
        arr = np.load(path / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        if not arr.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous")
        return arr

    x, y, row, col, freq, train = map(
        read, ("x", "y", "rowptr", "col", "nfeat_counts", "train_idx")
    )
    n, width = x.shape
    classes = int(json.loads((path / "dataset.json").read_text())["features"]["num_classes"])
    if not n or not width or classes < 2 or x.dtype != np.float16:
        raise ValueError("Check FP16 feature dimensions and class count")
    if any(a.ndim != 1 or a.dtype != np.int64 for a in (row, col, train, y)):
        raise ValueError("Expected flat int64 rowptr, col, train_idx and y")
    if row.size != n + 1 or row[0] != 0 or row[-1] != col.size:
        raise ValueError("CSC boundaries disagree with graph dimensions")
    if y.size != n or freq.shape != (n,) or freq.dtype.kind not in "if":
        raise ValueError("Check labels and node access counters")
    if train.size < 1024 or train.min() < 0 or train.max() >= n:
        raise ValueError("Need at least one batch of valid training node IDs")
    return width, classes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--out", type=Path, required=True, help="New run directory")
    p.add_argument("--cache-gib", type=float, default=15.0)
    p.add_argument("--init-weights", action="store_true", help="Create missing seed-0 states")
    args = p.parse_args()
    path = data_root() / (args.dataset + ".cache")
    width, classes = inspect(path)
    if args.cache_gib <= 2:
        p.error("The persistent budget must exceed the 2 GiB adjacency reservation")
    spec = cache_spec(path, args.cache_gib)
    cap = spec["feature_gib"]
    if cap <= 0 or args.out.exists():
        p.error("Use a fresh output directory and a budget with room for features")
    if args.init_weights:
        import torch
        from thesisgnn.models.factory import dgl_model
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        for kind, hidden in MODELS.items():
            target = WEIGHTS / f"{args.dataset}-{kind}-i{width}-h{hidden}-c{classes}-s0.pt"
            if not target.exists():
                torch.manual_seed(0)
                state = dgl_model(kind, width, hidden, classes).state_dict()
                with target.open("xb") as f:
                    torch.save(state, f)
    args.out.mkdir(parents=True)
    for name, phases in {
        "fixed": [(14, cap)] * 5,
        "changing": [(14, cap), (2, 0), (14, 0), (2, cap)] * 2,
    }.items():
        trace = {"phases": [{"cores": c, "feature_gib": g} for c, g in phases]}
        (args.out / (name + ".json")).write_text(json.dumps(trace, indent=2) + "\n")
    (args.out / "budget.json").write_text(json.dumps(spec, indent=2) + "\n")
    (args.out / "ceiling.txt").write_text(str(cap) + "\n")
    print("Feature ceiling (GiB):", cap)


if __name__ == "__main__":
    main()
