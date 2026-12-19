# HeteroBatch

**English** · [简体中文](docs/README.zh-CN.md)　|　[Reproduction guide](docs/REPRODUCE.en.md) · [Repository map](docs/README.md)

**Asynchronous sampling and feature delivery for single-GPU GNN training**

HeteroBatch trains GraphSAGE, GCN and single-head GAT on graphs whose topology and node features reside in host memory. It makes two scheduling decisions at different scales. One device samples the neighbors for a whole mini-batch. The CPU and GPU can then split the feature reads for that batch, row by row.

## Where to start

| Goal | Start here |
| --- | --- |
| Check the scheduling logic on a CPU | Run the two commands below after cloning |
| Train one model | [Set up the CUDA backend](docs/REPRODUCE.en.md#environment) and [prepare a graph](docs/REPRODUCE.en.md#data) |
| Compare policies or operators | [Run controlled comparisons](docs/REPRODUCE.en.md#comparisons) |
| Compare external systems or fanouts | [Check the additional dependencies](docs/REPRODUCE.en.md#baselines) |

## Quick check without graph data

Use Bash with Python, NumPy and PyTorch already available. CPU-only PyTorch works for these checks. If you already have a checkout, start in its root and skip the first two lines.

```bash
git clone https://github.com/YaoLingF/HeteroBatch.git
cd HeteroBatch
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -B checks/shared_policy.py
python -B checks/trajectory_policy.py
```

Each script should print JSON with `"status": "passed"`. The checks cover scheduling actions, trajectory replay and policy updates. With DGL installed, `python -B checks/block_models.py` also checks the three classifiers on small in-memory graphs.

## How the runtime works

1. **Prepare batches concurrently.** CPU workers prefetch adjacency lists and check static cache membership while assigning local node IDs. The GPU sampler can use a cached adjacency prefix and read the remaining topology from host memory. A bounded slot pool lets batches become ready out of order while preserving the order of model updates.
2. **Route feature reads.** For rows outside the static GPU cache, the CPU can gather features into pinned buffers for DMA transfer, or the GPU can read host memory through unified virtual addressing (UVA). Routing considers which processor already holds the node IDs.
3. **Reuse features across batches.** CPU sampling can share random keys across a short window. Outstanding references from batches already sampled guide dynamic cache admission. The timing of cache writes depends on when the first layer finishes reading the original values.
4. **Reduce model-specific overhead.** GraphSAGE can aggregate features directly from several sources. GCN can normalize an exclusively owned input in place. Single-head GAT can fuse edge scoring and normalization while retaining the native weighted aggregation.

The optional proximal policy optimization (PPO) controller adjusts sampling shares, feature routing and CPU thread quotas as resources change. It keeps outstanding work in flight and uses completion intervals late in each control window to evaluate the new allocation.

## Entry points

| Command | Use |
| --- | --- |
| [joint.py](joint.py) | Train with online scheduling, feature reuse and model-specific operators |
| [adaptive.py](adaptive.py) | Compare controllers under the same CPU and feature-cache schedule |
| [chapters.py](chapters.py) | Hold data delivery fixed and compare caching, operators or model quality |

Run from the repository root. The launchers use the `thesisgnn` package and locate native sources relative to the checkout. The [repository map](docs/README.md) traces these dependencies.

Full training requires Linux, 16 available logical CPUs, an NVIDIA GPU and [custom DGL](https://github.com/initzhang/dc_dgl/tree/mix). The standard DGL package lacks the cached sampler used by the training commands. The [guide](docs/REPRODUCE.en.md) separates CPU checks from the GPU steps and documents what has been verified.

This source release excludes datasets, weights, binaries, raw measurements and manuscripts. The model wrappers use standard DGL layers. See [third-party notices](THIRD_PARTY_NOTICES.txt) for attribution and implementation differences.
