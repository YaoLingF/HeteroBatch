# Reproducing HeteroBatch

**English** · [简体中文](../REPRODUCE.md)　|　[Project overview](../README.md) · [Repository map](README.md)

Run the examples from the checkout root in **one Linux Bash session**. Stop if a step fails. The commands use an external workspace so you can keep graph files, builds, checkpoints and logs out of the checkout.

- **CPU checks only** — With NumPy and PyTorch already installed, follow the [quick check](../README.md). The protocol tests in §1 also run without DGL or a dataset.
- **One training run** — Follow §§1–4. If you have a prepared cache, skip the Twitter conversion in §3.
- **Comparisons** — §5 covers individual mechanisms. §§6–7 cover the experiment suites. External baseline packages are only needed for §7.

**Verification scope.** CPU checks covered policy updates, experiment protocols and the three DGL model wrappers. On small blocks with identical weights and seeds, the wrappers matched the original outputs and parameter gradients under DGL 1.1.3 and PyTorch 2.0.1 CPU. Full GPU training on this release remains unverified. No historical results or weights are bundled.

<a name="contents"></a>

**Contents**

1. [Set up the workspace](#environment)
2. [Build the training backend](#backend)
3. [Prepare the graph](#data)
4. [Run one training job](#training)
5. [Isolate the mechanisms](#comparisons)
6. [Plan a multi-dataset ablation](#suites)
7. [Compare external systems and fanouts](#baselines)
8. [Interpret results](#metrics)

<a name="environment"></a>

## 1. Set up the workspace

[简体中文](../REPRODUCE.md#environment) · [Contents](#contents)

The reference GPU setup uses Python 3.9, PyTorch 2.0.1+cu118, CUDA Toolkit 11.8 and GCC/G++ 11. The isolated DGL interface checks for Python 3.9. You also need Git, CMake, OpenMP, Python development headers, an NVIDIA GPU and driver, NVML, `nvidia-smi` and `nvcc`.

Training selects the first 16 logical CPUs allowed by the process affinity mask and uses up to 14 for data preparation. To select a different set, supply 16 distinct, permitted CPU IDs separated by commas in `GNN_CPU_IDS`. Allow enough RAM to register memory-mapped graph and feature arrays as pinned host memory. Even a short GPU diagnostic opens the full graph.

Choose a fresh workspace. Adjust `CUDA_HOME` to the local toolkit. The [launcher](../scripts/python.sh) invokes `$W/envs/morph/bin/python` explicitly, even if another environment is active.

```bash
export THESISGNN_WORKSPACE_ROOT="$HOME/heterobatch-work"
export W="$THESISGNN_WORKSPACE_ROOT"
export THESISGNN_RESOURCE_ROOT="$W/resources"
export THESISGNN_DATA_ROOT="$W/datasets/prepared"
export THESISGNN_WEIGHTS_ROOT="$W/resources/checkpoints/initial"
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export DGLBACKEND=pytorch
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$W"/{envs,external,resources,runs,wheels} "$THESISGNN_DATA_ROOT"
python3.9 -m venv "$W/envs/morph"
source "$W/envs/morph/bin/activate"
python -m pip install 'pip<25.3' -r requirements.txt
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install 'networkx<3.3' requests tqdm
```

### Check the scheduling and experiment protocols

```bash
CHECKS=$(mktemp -d "$W/runs/checks.XXXXXXXX")
python -B checks/shared_policy.py
python -B checks/trajectory_policy.py
python -B checks/joint_protocol.py --out "$CHECKS/protocol.json"
python -B checks/supplement_protocol.py --out "$CHECKS/supplement.json"
```

The first two checks exercise policy updates. The other two validate command generation, work pairing and timing rules with synthetic inputs. Each should report `passed`. If you only want these checks, a CPU build of PyTorch is sufficient. With an existing environment, set the workspace paths, create `$W/runs` and skip the installation commands.

<a name="backend"></a>

## 2. Build the training backend

[简体中文](../REPRODUCE.md#backend) · [Contents](#contents)

The training sampler calls `dgl.sampling.sample_neighbors_with_cache` from [dc_dgl, branch mix](https://github.com/initzhang/dc_dgl/tree/mix). Keep it separate from the official DGL environment used by some baselines. The example pins a revision containing the API. The exact historical build is unknown. Build on the training host and select CUDA architecture flags for your GPU if needed.

```bash
git clone --branch mix https://github.com/initzhang/dc_dgl.git "$W/external/dc_dgl"
(
  set -e
  cd "$W/external/dc_dgl"
  git checkout b11de6a49526d6ff6cf94358cf33fc9d950bb8a1
  git submodule update --init --recursive
  cmake -S . -B build -DUSE_CUDA=ON -DBUILD_TORCH=ON \
    -DTORCH_PYTHON_INTERPS="$(command -v python)" -DCMAKE_BUILD_TYPE=Release
  cmake --build build -j4
  cd python
  python -m pip install --no-build-isolation .
)
python -c 'import dgl,torch; assert torch.cuda.is_available(); assert hasattr(dgl.sampling,"sample_neighbors_with_cache"); print(dgl.__version__,torch.__version__)'
```

### Check the wrappers and build the isolated Cython interface

The [builder](../scripts/build_ffi.py) expects `libdgl.so` inside the installed `dgl` package. The plan inspects files only. The build uses a single Cython wheel for the active Python and platform. The resource lock waits for other GPU compute processes reported by `nvidia-smi` to exit.

```bash
python -B checks/block_models.py
python -m pip download --only-binary=:all: --no-deps -d "$W/wheels" Cython==0.29.37
bash scripts/python.sh scripts/build_ffi.py --plan
wheels=("$W"/wheels/*ython-0.29.37-*.whl)
if [[ ${#wheels[@]} -eq 1 && -f "${wheels[0]}" ]]; then
    bash scripts/python.sh scripts/build_ffi.py --build --cython-wheel "${wheels[0]}"
else
    echo "Expected one matching Cython 0.29.37 wheel in $W/wheels" >&2
fi
```

Check for `$W/resources/.cache/build/dgl-cython-ffi/build-manifest.json` before training. A build requires a new destination. Use a fresh workspace if the interpreter, DGL or toolchain changes. `THESISGNN_FFI=installed` is a diagnostic alternative that changes the runtime configuration. The comparison suites still check for the manifest. Allow time for JIT compilation of C++/CUDA operators on first use.

<a name="data"></a>

## 3. Prepare the graph

[简体中文](../REPRODUCE.md#data) · [Contents](#contents)

### Option A · Convert Twitter-2010

Obtain the original and transposed graphs from [LAW](https://law.di.unimi.it/webdata/twitter-2010/) under the provider's terms. Place `twitter-2010.graph`, `twitter-2010.properties`, `twitter-2010-t.graph` and `twitter-2010-t.properties` in `$W/raw/twitter`. Use JDK 11 or later. Put [WebGraph](https://webgraph.di.unimi.it/) and its dependency JARs in `$W/external/webgraph`.

Use an empty scratch directory and a new `twitter.cache` path. The decoder creates files exclusively. The preparation script also refuses existing feature and weight files. Allow disk space for both raw graphs, decoded intermediates and reordered arrays at the same time.

```bash
mkdir -p "$W/twitter-build" "$W/twitter-tmp"
export CP="$W/external/webgraph/*:$W/twitter-build"
javac -cp "$CP" -d "$W/twitter-build" scripts/twitter/DecodeTwitter.java
java -cp "$CP" DecodeTwitter "$W/raw/twitter" "$W/twitter-tmp"
g++ -O3 -std=c++17 -shared -fPIC -fopenmp scripts/twitter/reorder.cpp \
    -o "$W/twitter-build/reorder.so"
T="$THESISGNN_DATA_ROOT/twitter.cache"
bash scripts/python.sh scripts/twitter/prepare_twitter.py \
    --temporary "$W/twitter-tmp" --reorder-lib "$W/twitter-build/reorder.so" \
    --out "$T" --features "$T/x.npy" --weights "$THESISGNN_WEIGHTS_ROOT"
```

The decoder merges incoming and outgoing edges and removes duplicates. The [preparation script](../scripts/twitter/prepare_twitter.py) selects training roots, runs three GPU presampling passes and reorders nodes using adjacency access density. It creates 256-dimensional synthetic features, synthetic labels and seed-0 weights for all three models. Use Twitter for throughput measurements only.

### Option B · Use an existing cache

Place one cache under `$THESISGNN_DATA_ROOT/<dataset>.cache/` for each dataset. Supported names are `twitter`, `uk` and `ogbn-papers100M`. Store C-contiguous NumPy arrays with the same node numbering across all files. Let N denote the number of nodes, E the number of edges and D the feature width.

| File | Contract |
| --- | --- |
| `dataset.json` | Integer class count in `features.num_classes` |
| `rowptr.npy`, `col.npy` | Flat int64 CSC pointers of length N+1 and source IDs of length E, grouped by destination |
| `x.npy`, `y.npy` | FP16 features [N, D] and int64 labels [N] |
| `train_idx.npy` | Flat int64 training IDs with at least 1,024 entries |
| `nfeat_counts.npy` | N signed integer or floating-point access counts for ranking features |
| `adj_counts.npy` | N adjacency access counts for native external baselines |
| `valid_idx.npy` | Validation IDs for real-label evaluation on ogbn-papers100M |

Only Twitter has a bundled converter. For [UK-2006-05](https://law.di.unimi.it/webdata/uk-2006-05/) use synthetic features and labels for systems tests. For [ogbn-papers100M](https://ogb.stanford.edu/docs/nodeprop/) preserve official features, labels and splits. Exclude unlabeled nodes from supervised splits. Build bidirectional adjacency, profile accesses and apply the same permutation to topology, arrays and splits. Load only trusted checkpoints.

<a name="training"></a>

## 4. Run one training job

[简体中文](../REPRODUCE.md#training) · [Contents](#contents)

Choose a dataset and model. The model names `sage`, `gcn` and `gat` select three-layer GraphSAGE, GCN and single-head GAT with hidden widths of 256, 16 and 64, respectively. The default batch size is 1,024 and fanouts are 15, 10 and 5 from the roots outwards.

```bash
DATASET=twitter
MODEL=sage
RUN="$W/runs/$DATASET-$MODEL-$(date +%Y%m%d-%H%M%S)"
bash scripts/python.sh scripts/prepare_run.py --dataset "$DATASET" --out "$RUN" --init-weights
CAP=$(cat "$RUN/ceiling.txt")
```

[prepare_run.py](../scripts/prepare_run.py) checks shapes, types and CSC boundaries without scanning every edge. It requires a **new** `RUN` directory. The `--init-weights` flag creates missing seed-0 weights for all three models and preserves existing files.

| Output | Meaning |
| --- | --- |
| `budget.json`, `ceiling.txt` | Cache allocation and feature ceiling in GiB. The default 15 GiB covers labels, up to 2 GiB of adjacency and a whole number of feature rows. Directories, workspaces, training tensors and the CUDA context need additional memory. Pass the computed `CAP` to `--feature-ceiling-gib`. |
| `fixed.json` | Five epochs with 14 worker CPUs and the full feature budget. The online controller can still change the allocation of work. |
| `changing.json` | Two repetitions of four epochs with 14 CPUs and full cache, 2 and zero, 14 and zero, then 2 and full. Only the feature cache changes in size. |

### Check a limited run

```bash
bash scripts/python.sh joint.py --dataset "$DATASET" --model "$MODEL" \
    --trace "$RUN/fixed.json" --feature-ceiling-gib "$CAP" \
    --root-seed 160001 --policy-seed 2701 --max-batches 64 --out "$RUN/smoke.json"
```

```bash
python -B - "$RUN/smoke.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    report = json.load(f)
arms = [a for a in report["arms"] if a["controller"] == "ppo-resource"]
assert report["status"] == "complete" and not report["source_changed_during_run"]
assert len(arms) == 1 and arms[0]["status"] == "complete"
print("Smoke check passed")
PY
```

The limit of 64 batches applies to each epoch. This run checks integration and must be excluded from performance comparisons. If it fails, inspect `smoke.json` and use a fresh output filename for the retry.

### Train and summarize

```bash
bash scripts/python.sh joint.py --dataset "$DATASET" --model "$MODEL" \
    --trace "$RUN/fixed.json" --feature-ceiling-gib "$CAP" \
    --root-seed 160001 --policy-seed 2701 --out "$RUN/full.json"
python -B - "$RUN/full.json" <<'PY'
import json, sys
from experiments.joint_protocol import result_metrics
with open(sys.argv[1]) as f:
    print(result_metrics(json.load(f), warmup=1, candidate=True))
PY
```

The result JSON includes the per-controller `arms` and per-epoch `epochs`. Model and policy files are written beside the JSON in a directory named after its stem. To switch datasets or models, repeat this section with a fresh `RUN`. Use `--validate` only with `ogbn-papers100M` and its validation IDs.

<a name="comparisons"></a>

## 5. Isolate the mechanisms

[简体中文](../REPRODUCE.md#comparisons) · [Contents](#contents)

Use `DATASET`, `RUN` and `CAP` from §4. These commands start training immediately. Each output filename must be unused.

### Scheduling

Compare online PPO, frozen PPO, LinUCB with memory and fixed allocation on GraphSAGE. All four controllers encounter the same eight-epoch resource trace. The first 16 batches in a control window are excluded from the policy score but remain in the job timing.

```bash
bash scripts/python.sh adaptive.py --dataset "$DATASET" --model sage \
    --trace "$RUN/changing.json" --feature-ceiling-gib "$CAP" \
    --execution-space shared --lookahead 16 --score-discard 16 \
    --root-seed 245701 --policy-seed 3817 \
    --controllers ppo-resource ppo-resource-frozen linucb-memory fixed-cpu-shared \
    --out "$RUN/schedule.json"
```

### Caching and operators

The following commands hold data delivery fixed. Run the `common` assignment before using any of the four commands. The cache comparison uses GraphSAGE. The other three commands compare native operators with direct aggregation, guarded buffer reuse and attention normalization, respectively.

```bash
common=(--dataset "$DATASET" --cache-gib 15 --epochs 5 --repeats 3 --root-seed 256701 --variant-order cyclic)
bash scripts/python.sh chapters.py "${common[@]}" --task c2 --model sage \
    --c2-cache-modes off future all --variants W1-off W1-future W16-off W16-all W16-future \
    --out "$RUN/cache.json"
bash scripts/python.sh chapters.py "${common[@]}" --task compute --model sage \
    --variants native direct --out "$RUN/sage.json"
bash scripts/python.sh chapters.py "${common[@]}" --task compute --model gcn \
    --pool-reclaim --variants native guarded-pool-reclaim --out "$RUN/gcn.json"
bash scripts/python.sh chapters.py "${common[@]}" --task compute --model gat \
    --gat-normalizer --variants native normalizer --out "$RUN/gat.json"
```

`W1` and `W16` denote the sampling windows. `off` keeps only static caching. `all` admits all eligible candidates and `future` gates admission using remaining references. Compare `W16-all` with `W16-future` to isolate the admission decision. Compare `W1-future` with `W16-future` to study window length.

<a name="suites"></a>

## 6. Plan a multi-dataset ablation

[简体中文](../REPRODUCE.md#suites) · [Contents](#contents)

**Suite paths.** The launchers in this section and §7 expect `$W/external/cuda-11.8-complete`. Check the target even if the link already exists. Continue only when the reported compiler is the intended one.

```bash
CUDA_LINK="$W/external/cuda-11.8-complete"
if [[ ! -e "$CUDA_LINK" && ! -L "$CUDA_LINK" ]]; then
    ln -s "$CUDA_HOME" "$CUDA_LINK"
fi
test -x "$CUDA_LINK/bin/nvcc" && "$CUDA_LINK/bin/nvcc" --version
```

For the [ablation suite](../experiments/chapter_ablation_suite.py), prepare all three caches and initial weights. This command reads graph metadata and creates a source snapshot and `protocol.json`. It does not launch training.

```bash
bash scripts/python.sh -m experiments.chapter_ablation_suite --out "$W/runs/ablation"
```

Review the plan, then repeat the command with `--execute`. The scheduling comparison uses GraphSAGE on UK and ogbn-papers100M. Cache and operator tests cover all three graphs. Inspect `summary/REPORT.md`, `summary/runs.csv` and `summary/comparisons.csv` in the campaign directory.

A repeated campaign can reuse its saved protocol and source snapshot. Pick a different output directory after changing the code, environment or inputs. Plans and logs can contain local paths. Keep them outside the checkout.

<a name="baselines"></a>

## 7. Compare external systems and fanouts

[简体中文](../REPRODUCE.md#baselines) · [Contents](#contents)

This section is optional. Both suites read the selected graph caches and check external dependencies even in planning mode. Complete the CUDA path check in §6 first. The [dependency checks](../experiments/joint_suite.py) use paths relative to `$W` and expect the Cython build manifest from §2.

| Component | Required layout |
| --- | --- |
| Official stack | `envs/official/bin/python` with official DGL 1.1.3+cu118 and, where needed, PyG 2.3.1 and compatible torch-sparse and torch-scatter extensions |
| [MorphGL](https://github.com/initzhang/MorphGL) and DUCATI | `baselines/MorphGL` including `loaders.py`, `MorphGL/profiler.py` and `third_party/ducati/DualCacheAllocator.py`. The checkout must handle FP16 features and the shared input layout. For `src/readonly_graph.py` use a copy of [registration.py](../thesisgnn/data/registration.py). |
| [SALIENT](https://github.com/MITIBMxGraph/SALIENT_artifact) | `external/SALIENT_artifact_d89c185` containing `fast_trainer/train.py` and `native-build/lib/fast_sampler.so` |
| PyG main comparison | `external/pyg-lib-0.4.0-pt20cu118/extracted` and `baselines/pyglib_block_adapter.py` with `PyGLibCollate(data, fanouts)` |

External checkouts, their local adaptations and binaries are not bundled. If the PyG adapter is unavailable, add `--baselines dgl-uva dgl-uva-nocache` to the main command for the two DGL baselines only. This option does not change the fanout suite.

### Main comparison

The defaults cover all datasets and models. For a Twitter-only setup, add `--datasets twitter --models sage`.

```bash
bash scripts/run_joint_baselines.sh --out "$W/runs/main" --epochs 5 --warmup 1 \
    --cache-gib 15 --native-cpu-queue 48 --repeats 1
```

### Fanout sensitivity

This example uses UK. Change `--datasets uk` to `--datasets twitter` if needed. The suite compares 10, 5, 5 and 20, 10, 5 against external implementations. Obtain the default 15, 10, 5 configuration from the matching main run.

```bash
bash scripts/python.sh -m experiments.supplement_suite --out "$W/runs/fanout" \
    --datasets uk --cache-gib 15 --cpu-queue 48 --fanout-only
```

Check `protocol.json` and `commands.json` in each output directory. To run a suite, append `--execute` to its command with the same options. A successful plan validates the launch configuration only.

<a name="metrics"></a>

## 8. Interpret results

[简体中文](../REPRODUCE.md#metrics) · [Contents](#contents)

Use complete runs with unchanged sources. Keep the hardware, versions, input preparation, seeds, budget, repeat count and timing scope alongside any reported numbers. See [result_metrics](../experiments/joint_protocol.py) for the timing definitions.

| Field | Scope |
| --- | --- |
| `mean_epoch_seconds` | Mean duration of epochs 2–5 for the five-epoch run with one warmup epoch |
| `net_seconds` | Net job duration, including the first epoch and online updates. Compare this across the entire eight-epoch resource trace. |
| `preparation_plus_net_seconds` | Preparation time plus net job duration |

Compute speedup as reference time divided by candidate time for the same task and timing scope. Use a geometric mean across tasks. State whether cache hits are divided by all cold requests or only by rows that query the dynamic cache. Report logical writes separately from PCIe traffic. Distinguish peak allocated memory, peak reserved memory and sampled NVML usage. Memory savings alone do not establish an end-to-end speedup.
