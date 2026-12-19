# HeteroBatch

**Asynchronous Sampling and Feature Delivery for Single-GPU GNN Training**

HeteroBatch trains sampled graph neural networks when the graph and feature table live in host memory. It prepares several mini-batches concurrently and updates model parameters in the original batch order. The runtime can assign an entire sampling job to one processor while splitting its feature reads between the CPU and GPU.

[Reproduction guide / 中文复现指南](REPRODUCE.md) · [Third-party notices](THIRD_PARTY_NOTICES.txt)

## How a batch moves through the system

1. **Sample neighbors.** CPU workers prefetch adjacency lists and assign local node IDs. The first visit to a node also records static-cache membership. This avoids a second pass over the input IDs. The alternative GPU sampler accesses host adjacency through UVA and a cached prefix.
2. **Fetch features.** The GPU reads resident rows from device memory. For the remaining rows, the CPU can gather into pinned buffers for DMA, or the GPU can read host memory directly. Routing considers which side already holds the node IDs.
3. **Reuse rows.** CPU sampling can share random keys within a short window. A count of outstanding references from prepared batches guides dynamic cache admission. Cache writes respect the first layer's read dependencies.
4. **Train in order.** A bounded pool of batch slots supports out-of-order readiness. GraphSAGE can aggregate directly from multiple feature sources. GCN can normalize an exclusively owned input in place. Single-head GAT can fuse edge scoring and normalization.

An optional PPO controller adjusts sampling shares, feature routing and CPU thread quotas. The controller observes resource limits and pipeline state. Its feedback uses the tail of each control window to reduce contamination from previously dispatched work. Faster steady-state training, controller adaptation, cache reuse and peak memory are measured separately.

## Quick start without a dataset

Run from the checkout with Python, NumPy and PyTorch. These checks exercise action selection, replay, trajectory construction and online updates on the CPU.

```bash
git clone https://github.com/YaoLingF/HeteroBatch.git
cd HeteroBatch
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -B checks/shared_policy.py
python -B checks/trajectory_policy.py
```

Both checks should print JSON containing `"status": "passed"`. With DGL installed, `python -B checks/block_models.py` also exercises all three model adapters on in-memory blocks.

## Source map

| Path | Purpose |
| --- | --- |
| [joint.py](joint.py) | Combined training with online scheduling, feature reuse and model-specific operators |
| [adaptive.py](adaptive.py) | Compare scheduling policies on a controlled CPU and cache trace |
| [chapters.py](chapters.py) | Fixed-supply comparisons for cache policies, operators and model quality |
| [sampling](thesisgnn/sampling) · [runtime](thesisgnn/runtime) | Sampling backends, batch queues, stream ordering and slot lifetimes |
| [supply](thesisgnn/supply) · [scheduling](thesisgnn/scheduling) | Data routing, cache partitions, resource-aware controllers |
| [compute](thesisgnn/compute) · [kernels](thesisgnn/kernels) | PyTorch integration and JIT-compiled C++/CUDA kernels |
| [scripts](scripts) · [experiments](experiments) | Input preparation, build tools, experiment protocols and summarizers |
| [checks](checks) · [configs](configs) | Focused checks and example resource schedules |

The internal Python package retains the name `thesisgnn`. Run from the source checkout so that the launchers can locate native sources and build metadata.

## Scope

Full training targets Linux, 16 available logical CPUs, an NVIDIA GPU and a CUDA-enabled [custom DGL backend](https://github.com/initzhang/dc_dgl/tree/mix). Standard DGL alone lacks the cached sampler used by the training entry points. The [guide](REPRODUCE.md) covers building the backend, preparing Twitter-2010, running a short diagnostic, launching the experiment suites and interpreting their output.

This is a source release. Datasets, checkpoints, compiled libraries, raw measurements and manuscripts are excluded. The DGL classifier wrappers were reimplemented using standard layers for this release. Benchmark replication requires locally prepared inputs and dependencies. Exact parity with earlier runs has not been verified.
