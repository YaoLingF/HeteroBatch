"""Prepare one shared Twitter-2010 workload and the matched initial weights."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from thesisgnn.utils.common import MODELS


NODES = 41_652_230
WIDTH = 256
CLASSES = 100
FANOUTS = [5, 10, 15]
BATCH_SIZE = 1024
SEED = 0


def warm_counts(rows, cols, train):
    import dgl
    from thesisgnn.data.dataset import HostRegistration

    graph = dgl.graph(("csc", (torch.from_numpy(rows), torch.from_numpy(cols),
                              torch.empty(0, dtype=torch.int64))), num_nodes=NODES).formats("csc")
    owner = HostRegistration([torch.from_numpy(rows), torch.from_numpy(cols)], graph)
    device_train = torch.from_numpy(train).cuda()
    adjacency = torch.zeros(NODES, device="cuda")
    features = torch.zeros_like(adjacency)
    sampler = dgl.dataloading.NeighborSampler(FANOUTS)
    try:
        for epoch in range(3):
            roots = device_train[torch.randperm(device_train.numel(), device="cuda")]
            for batch in range(roots.numel() // BATCH_SIZE):
                offset = batch * BATCH_SIZE
                inputs, _, blocks = sampler.sample(graph, roots[offset:offset + BATCH_SIZE])
                features[inputs] += 1
                for block in blocks:
                    adjacency[block.dstdata[dgl.NID]] += 1
                if (batch + 1) % 100 == 0:
                    print(f"Presampling {epoch + 1}/3, {batch + 1} batches", flush=True)
        return adjacency.cpu().numpy(), features.cpu().numpy()
    finally:
        owner.close()


def write_topology(out, temporary, library):
    rows = np.memmap(temporary / "rowptr.i64", dtype=np.int64, mode="r", shape=(NODES + 1,))
    cols = np.memmap(temporary / "col.i64", dtype=np.int64, mode="r", shape=(int(rows[-1]),))
    directed_degree = np.memmap(temporary / "original-indegree.i64", dtype=np.int64,
                                mode="r", shape=(NODES,))
    rng = np.random.default_rng(SEED)
    probability = np.log1p(directed_degree)
    probability /= probability.sum()
    train = rng.choice(NODES, int(NODES * .01), replace=False, p=probability)
    del probability
    adjacency, features = warm_counts(rows, cols, train)
    degrees = np.diff(rows)
    priority = adjacency / (degrees.astype(np.float32) + 1)
    new_to_old = np.argsort(-priority, kind="stable")
    old_to_new = np.empty_like(new_to_old)
    old_to_new[new_to_old] = np.arange(NODES)
    np.save(out / "train_idx.npy", np.sort(old_to_new[train]))
    np.save(out / "adj_counts.npy", adjacency[new_to_old])
    np.save(out / "nfeat_counts.npy", features[new_to_old])
    rows_out = np.lib.format.open_memmap(out / "rowptr.npy", mode="w+", dtype=np.int64,
                                         shape=(NODES + 1,))
    rows_out[0] = 0
    np.cumsum(degrees[new_to_old], out=rows_out[1:])
    assert int(rows_out[-1]) == int(rows[-1])
    cols_out = np.lib.format.open_memmap(out / "col.npy", mode="w+", dtype=np.int64,
                                         shape=(int(rows[-1]),))
    remap = ctypes.CDLL(str(library)).remap_neighbors
    ptr = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS")
    remap.restype = None
    remap.argtypes = [ptr] * 6 + [ctypes.c_int64]
    remap.restype = None
    print("Writing reordered bidirected topology", flush=True)
    remap(rows, cols, rows_out, new_to_old, old_to_new, cols_out, NODES)
    rows_out.flush()
    cols_out.flush()
    return int(rows_out[-1]), int(train.size)


def write_features(out, feature_file):
    rng = np.random.default_rng(SEED)
    if feature_file.exists() or (out / "x.npy").exists():
        raise FileExistsError(feature_file)
    features = np.lib.format.open_memmap(feature_file, mode="w+", dtype=np.float16,
                                         shape=(NODES, WIDTH))
    chunk = 131072
    for start in range(0, NODES, chunk):
        stop = min(start + chunk, NODES)
        features[start:stop] = rng.integers(0, 2048, (stop - start, WIDTH),
                                            dtype=np.uint16).astype(np.float16) * np.float16(1 / 2048)
        if start % (chunk * 32) == 0:
            print(f"Feature rows: {stop:,}/{NODES:,}", flush=True)
    features.flush()
    if feature_file.resolve() != (out / "x.npy").resolve():
        (out / "x.npy").symlink_to(feature_file.resolve())
    np.save(out / "y.npy", rng.integers(0, CLASSES, NODES, dtype=np.int64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--temporary", type=Path, required=True)
    parser.add_argument("--reorder-lib", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--resume-topology", action="store_true")
    args = parser.parse_args()
    import dgl
    from thesisgnn.models.factory import dgl_model

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    dgl.seed(SEED)
    args.out.mkdir(parents=True, exist_ok=args.resume_topology)
    if args.resume_topology:
        edges = int(np.load(args.out / "rowptr.npy", mmap_mode="r")[-1])
        train = len(np.load(args.out / "train_idx.npy", mmap_mode="r"))
        assert edges == np.load(args.out / "col.npy", mmap_mode="r").size
    else:
        edges, train = write_topology(args.out, args.temporary, args.reorder_lib)
    # The caller can reclaim the scratch volumes after a successful topology write.
    print(f"Topology ready: {NODES:,} nodes, {edges:,} arcs, {train:,} train nodes", flush=True)
    write_features(args.out, args.features)
    args.weights.mkdir(parents=True, exist_ok=True)
    for kind, hidden in MODELS.items():
        torch.manual_seed(SEED)
        weights = args.weights / f"twitter-{kind}-i{WIDTH}-h{hidden}-c{CLASSES}-s{SEED}.pt"
        with weights.open("xb") as dst:
            torch.save(dgl_model(kind, WIDTH, hidden, CLASSES).state_dict(), dst)
        with weights.open("rb") as stream:
            print(kind, "initial weights SHA256", hashlib.sha256(stream.read()).hexdigest())
    metadata = {
        "name": "twitter",
        "source": "https://law.di.unimi.it/webdata/twitter-2010/",
        "raw_graph_md5": "44386aaeaed6c19004e24157b3636d63",
        "raw_transpose_md5": "84870c1ac5ed7a4d567998b8b7e82589",
        "nodes": NODES,
        "directed_arcs": 1_468_365_182,
        "bidirected_arcs": edges,
        "train_nodes": train,
        "train_sampling": "1 percent without replacement, weighted by log1p of directed in-degree",
        "ordering": "Stable descending adjacency sample count per (in-degree + 1)",
        "presampling": {"epochs": 3, "fanouts": FANOUTS, "batch_size": BATCH_SIZE,
                        "drop_last": True, "dgl_version": dgl.__version__},
        "seed": SEED,
        "features": {"width": WIDTH, "dtype": "float16", "num_classes": CLASSES,
                     "synthetic": True, "label_dtype": "int64"},
    }
    (args.out / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
