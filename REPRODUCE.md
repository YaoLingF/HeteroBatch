# HeteroBatch 复现指南

[English](docs/REPRODUCE.en.md) · **简体中文**　|　[项目简介](docs/README.zh-CN.md) · [仓库导览](docs/README.md)

从仓库根目录开始，在**同一个 Linux Bash 会话**中依次执行。遇到错误请先排查，再继续下一步。示例将图数据、编译产物、权重和日志放在仓库外的工作目录中。

- **只做 CPU 检查**　已有 NumPy 和 PyTorch 时，可直接运行[快速检查](docs/README.zh-CN.md)。第 1 节的协议检查也无需 DGL 或图数据。
- **训练一个模型**　按第 1～4 节操作。已有预处理缓存时，可跳过第 3 节的 Twitter 转换步骤。
- **开展对照实验**　第 5 节比较单项机制，第 6～7 节介绍实验套件。只有第 7 节需要外部基线。

**验证范围**　已在 CPU 上检查策略更新、实验协议和三种 DGL 模型封装。在 DGL 1.1.3 和 PyTorch 2.0.1 CPU 环境中使用相同的小型采样块、权重和随机种子时，三种模型的输出和参数梯度均与原封装一致。发布版尚未完成全规模 GPU 训练，仓库也未附带历史结果或权重。

<a name="contents"></a>

**目录**

1. [配置环境与工作目录](#environment)
2. [构建训练后端](#backend)
3. [准备图数据](#data)
4. [运行单项训练](#training)
5. [分别验证调度、缓存与算子](#comparisons)
6. [生成多数据集消融计划](#suites)
7. [比较外部系统与采样扇出](#baselines)
8. [解读结果](#metrics)

<a name="environment"></a>

## 1. 配置环境与工作目录

[English](docs/REPRODUCE.en.md#environment) · [目录](#contents)

GPU 参考环境为 Python 3.9、PyTorch 2.0.1+cu118、CUDA Toolkit 11.8 和 GCC/G++ 11。独立 DGL 接口会检查 Python 版本，要求使用 3.9。还需准备 Git、CMake、OpenMP、Python 开发头文件、NVIDIA GPU 与驱动、NVML、`nvidia-smi` 和 `nvcc`。

训练进程默认选取允许使用的前 16 个逻辑 CPU，其中最多 14 个用于数据准备。如需手动指定，可将 16 个互不重复且允许使用的编号用逗号分隔，写入 `GNN_CPU_IDS`。图和特征通过内存映射加载，并在主存中进行锁页注册。即使只做少量批次的 GPU 诊断，也需要容纳完整图。

选择全新的工作目录，按本机工具链修改 `CUDA_HOME`。[启动脚本](scripts/python.sh)明确调用 `$W/envs/morph/bin/python`，不会自动选用当前激活的其他环境。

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

### 检查调度逻辑和实验协议

```bash
CHECKS=$(mktemp -d "$W/runs/checks.XXXXXXXX")
python -B checks/shared_policy.py
python -B checks/trajectory_policy.py
python -B checks/joint_protocol.py --out "$CHECKS/protocol.json"
python -B checks/supplement_protocol.py --out "$CHECKS/supplement.json"
```

前两项检查策略更新，后两项使用合成输入检查命令生成、实验配对与计时规则。每项均应报告 `passed`。如果只做这四项检查，CPU 版 PyTorch 即可。已有环境时，设置工作目录变量并创建 `$W/runs` 后即可跳过安装命令。

<a name="backend"></a>

## 2. 构建训练后端

[English](docs/REPRODUCE.en.md#backend) · [目录](#contents)

训练采样器调用 [dc_dgl 的 mix 分支](https://github.com/initzhang/dc_dgl/tree/mix)提供的 `dgl.sampling.sample_neighbors_with_cache`。请将它与部分外部基线使用的官方 DGL 安装在不同环境中。示例固定到包含该接口的上游版本，历史实验的精确构建版本尚未锁定。请在训练机上编译，必要时按目标 GPU 设置 CUDA 架构参数。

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

### 检查模型封装并构建独立 Cython 接口

[构建脚本](scripts/build_ffi.py)要求已安装的 `dgl` 包内含有 `libdgl.so`。`--plan` 只检查构建条件，`--build` 需要与当前 Python 和平台匹配的单个 Cython wheel。若 `nvidia-smi` 检测到其他 GPU 计算进程，资源锁会等待这些进程退出。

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

训练前确认 `$W/resources/.cache/build/dgl-cython-ffi/build-manifest.json` 已生成。构建目标目录必须尚不存在。更换解释器、DGL 或工具链后建议使用新的工作目录。`THESISGNN_FFI=installed` 可用于诊断，但会改变运行配置，外部对照套件仍会检查构建清单。第一次运行还需为 C++/CUDA 算子的即时编译预留时间。

<a name="data"></a>

## 3. 准备图数据

[English](docs/REPRODUCE.en.md#data) · [目录](#contents)

### 方式 A · 转换 Twitter-2010

按数据提供方的使用条件从 [LAW](https://law.di.unimi.it/webdata/twitter-2010/) 获取原图和转置图。将 `twitter-2010.graph`、`twitter-2010.properties`、`twitter-2010-t.graph` 和 `twitter-2010-t.properties` 放入 `$W/raw/twitter`。使用 JDK 11 或更新版本，将 [WebGraph](https://webgraph.di.unimi.it/) 及其依赖的 JAR 文件放入 `$W/external/webgraph`。

请使用空的临时目录和新的 `twitter.cache` 路径。解码器拒绝覆盖同名文件，预处理脚本也会拒绝覆盖已有的特征和权重。需要为原图、转置图、解码中间文件和重排后的数组同时预留磁盘空间。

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

解码器合并入边与出边并去重。[预处理脚本](scripts/twitter/prepare_twitter.py)选取训练根节点，在 GPU 上预采样三轮，按邻接访问密度重排节点，并生成 256 维合成特征、合成标签和三种模型的种子 0 初始参数。Twitter 仅用于吞吐测试。

### 方式 B · 使用已有缓存

每张图对应一个 `$THESISGNN_DATA_ROOT/<dataset>.cache/` 目录。数据集名称为 `twitter`、`uk` 或 `ogbn-papers100M`。NumPy 数组须按 C 顺序连续存储，所有文件使用相同的节点编号。下表中 N、E 和 D 分别表示节点数、边数和特征维度。

| 文件 | 格式及用途 |
| --- | --- |
| `dataset.json` | `features.num_classes` 记录类别总数，取整数 |
| `rowptr.npy`、`col.npy` | 一维 int64 CSC 列指针和源节点编号，长度为 N+1 和 E，按目的节点组织入邻居 |
| `x.npy`、`y.npy` | FP16 特征矩阵 [N, D] 和 int64 标签 [N] |
| `train_idx.npy` | 一维 int64 训练节点编号，至少 1,024 项 |
| `nfeat_counts.npy` | N 个有符号整数或浮点访问计数，用于特征热度排序 |
| `adj_counts.npy` | N 个邻接访问计数，部分外部基线需要 |
| `valid_idx.npy` | ogbn-papers100M 真实标签评估所需的验证节点编号 |

仓库仅提供 Twitter 转换程序。[UK-2006-05](https://law.di.unimi.it/webdata/uk-2006-05/) 使用合成特征和标签进行系统测试。[ogbn-papers100M](https://ogb.stanford.edu/docs/nodeprop/) 使用官方特征、标签与划分，未标记节点不参与监督。构建双向邻接并统计访问频率后，对拓扑、数组及数据划分执行相同的节点重编号。仅加载可信来源的权重。

<a name="training"></a>

## 4. 运行单项训练

[English](docs/REPRODUCE.en.md#training) · [目录](#contents)

选择数据集和模型。`sage`、`gcn` 和 `gat` 分别代表三层 GraphSAGE、GCN 和单头 GAT，隐藏维度依次为 256、16 和 64。默认批大小为 1,024，从根节点向外的采样扇出依次为 15、10 和 5。

```bash
DATASET=twitter
MODEL=sage
RUN="$W/runs/$DATASET-$MODEL-$(date +%Y%m%d-%H%M%S)"
bash scripts/python.sh scripts/prepare_run.py --dataset "$DATASET" --out "$RUN" --init-weights
CAP=$(cat "$RUN/ceiling.txt")
```

[prepare_run.py](scripts/prepare_run.py) 检查数组形状、类型和 CSC 边界，不会逐边扫描。`RUN` 必须是**尚未创建的目录**。`--init-weights` 为三种模型补齐缺失的种子 0 初始权重，保留已有文件。

| 输出文件 | 含义 |
| --- | --- |
| `budget.json`、`ceiling.txt` | 缓存分配明细和特征容量上限，单位为 GiB。默认 15 GiB 预算覆盖标签、最多 2 GiB 的邻接数据和按整行分配的特征。目录、工作区、训练张量与 CUDA 上下文另占显存。请将计算得到的 `CAP` 传给 `--feature-ceiling-gib`。 |
| `fixed.json` | 五轮均使用 14 个 CPU 工作核和全部特征缓存预算。资源条件固定，在线调度器仍可调整任务分工。 |
| `changing.json` | 四轮为一组，依次为 14 核开缓存、2 核关缓存、14 核关缓存、2 核开缓存，重复两组。开关仅作用于特征缓存。 |

### 先做小规模诊断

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

每轮最多运行 64 个批次。该任务只检查各模块能否协同运行，不纳入性能比较。若失败，请查看 `smoke.json`，重试时使用新的输出文件名。

### 运行完整训练并汇总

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

结果 JSON 中的 `arms` 记录各控制器的运行情况，`epochs` 记录逐轮结果。模型和策略文件保存在 JSON 旁边的同名目录下。切换数据集或模型时，请使用新的 `RUN` 重新执行本节。仅在使用 `ogbn-papers100M` 且备有验证节点编号时添加 `--validate`。

<a name="comparisons"></a>

## 5. 分别验证调度、缓存与算子

[English](docs/REPRODUCE.en.md#comparisons) · [目录](#contents)

沿用第 4 节的 `DATASET`、`RUN` 和 `CAP`。以下命令会直接启动训练，输出文件名不得与已有文件重复。

### 调度策略

在 GraphSAGE 上比较在线 PPO、冻结 PPO、带历史记忆的 LinUCB 和固定分工。四组使用相同的八轮资源变化轨迹。控制窗口中的前 16 个批次不参与策略评分，其耗时仍计入作业总时间。

```bash
bash scripts/python.sh adaptive.py --dataset "$DATASET" --model sage \
    --trace "$RUN/changing.json" --feature-ceiling-gib "$CAP" \
    --execution-space shared --lookahead 16 --score-discard 16 \
    --root-seed 245701 --policy-seed 3817 \
    --controllers ppo-resource ppo-resource-frozen linucb-memory fixed-cpu-shared \
    --out "$RUN/schedule.json"
```

### 缓存策略与模型算子

以下命令固定数据供给方式。单独运行其中一项时，请先执行 `common` 赋值语句。第一项在 GraphSAGE 上比较缓存策略。其余三项分别将直接聚合、受保护的缓冲区复用和注意力归一化优化与各自的原生实现比较。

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

`W1` 和 `W16` 表示采样窗口长度。`off` 只使用静态缓存，`all` 允许所有符合条件的候选行参与准入，`future` 根据剩余引用决定是否准入。比较 `W16-all` 与 `W16-future` 可以考察准入策略。比较 `W1-future` 与 `W16-future` 可以考察窗口长度。

<a name="suites"></a>

## 6. 生成多数据集消融计划

[English](docs/REPRODUCE.en.md#suites) · [目录](#contents)

**套件路径**　本节及第 7 节的启动程序均使用 `$W/external/cuda-11.8-complete`。若链接已存在，仍应确认它指向预期的 CUDA 工具链。下方命令显示的编译器版本正确后再继续。

```bash
CUDA_LINK="$W/external/cuda-11.8-complete"
if [[ ! -e "$CUDA_LINK" && ! -L "$CUDA_LINK" ]]; then
    ln -s "$CUDA_HOME" "$CUDA_LINK"
fi
test -x "$CUDA_LINK/bin/nvcc" && "$CUDA_LINK/bin/nvcc" --version
```

运行[消融套件](experiments/chapter_ablation_suite.py)前，请备齐三张图的缓存和各模型初始权重。以下命令读取图数据的元信息，生成源码快照与 `protocol.json`，不会启动训练。

```bash
bash scripts/python.sh -m experiments.chapter_ablation_suite --out "$W/runs/ablation"
```

核对计划后，在同一命令末尾添加 `--execute` 执行。调度对照使用 UK 和 ogbn-papers100M 上的 GraphSAGE，缓存与算子对照覆盖三张图。完成后查看实验目录下的 `summary/REPORT.md`、`summary/runs.csv` 和 `summary/comparisons.csv`。

重复使用实验目录可能会沿用已保存的协议和源码快照。更改代码、环境或输入后，请更换输出目录。计划与日志可能包含本地路径，请保存在仓库外。

<a name="baselines"></a>

## 7. 比较外部系统与采样扇出

[English](docs/REPRODUCE.en.md#baselines) · [目录](#contents)

本节为可选步骤。两套实验即使只生成计划，也会读取所选图的缓存并检查外部依赖。请先完成第 6 节的 CUDA 路径检查。[依赖检查程序](experiments/joint_suite.py)按 `$W` 定位下表中的文件，并要求存在第 2 节生成的 Cython 构建清单。

| 组件 | 路径与要求 |
| --- | --- |
| 官方框架环境 | `envs/official/bin/python` 使用官方 DGL 1.1.3+cu118，按需配备 PyG 2.3.1 及匹配的 torch-sparse 和 torch-scatter 扩展 |
| [MorphGL](https://github.com/initzhang/MorphGL) 与 DUCATI | `baselines/MorphGL` 下包含 `loaders.py`、`MorphGL/profiler.py` 和 `third_party/ducati/DualCacheAllocator.py`。需适配 FP16 特征与共享输入格式。`src/readonly_graph.py` 可使用 [registration.py](thesisgnn/data/registration.py) 的副本。 |
| [SALIENT](https://github.com/MITIBMxGraph/SALIENT_artifact) | `external/SALIENT_artifact_d89c185` 下包含 `fast_trainer/train.py` 和 `native-build/lib/fast_sampler.so` |
| 主实验的 PyG 对照 | `external/pyg-lib-0.4.0-pt20cu118/extracted` 及提供 `PyGLibCollate(data, fanouts)` 的 `baselines/pyglib_block_adapter.py` |

外部基线仓库、适配代码及编译产物需自行准备。如果缺少 PyG 适配器，可在主实验命令末尾添加 `--baselines dgl-uva dgl-uva-nocache`，只比较两种 DGL 配置。该选项不作用于扇出套件。

### 主实验

默认覆盖全部数据集和模型。若只准备了 Twitter，可添加 `--datasets twitter --models sage`。

```bash
bash scripts/run_joint_baselines.sh --out "$W/runs/main" --epochs 5 --warmup 1 \
    --cache-gib 15 --native-cpu-queue 48 --repeats 1
```

### 扇出敏感性实验

示例使用 UK，可按需将 `--datasets uk` 改为 `--datasets twitter`。套件分别在 10、5、5 和 20、10、5 两种扇出下进行外部对照。默认扇出 15、10、5 对应的结果应从相同条件下的主实验获取。

```bash
bash scripts/python.sh -m experiments.supplement_suite --out "$W/runs/fanout" \
    --datasets uk --cache-gib 15 --cpu-queue 48 --fanout-only
```

核对各输出目录下的 `protocol.json` 和 `commands.json`。确认无误后，保留原命令及选项并追加 `--execute`。成功生成计划仅代表启动配置通过检查。

<a name="metrics"></a>

## 8. 解读结果

[English](docs/REPRODUCE.en.md#metrics) · [目录](#contents)

仅比较运行完整且期间源码未变更的任务。记录硬件、软件版本、输入处理方式、种子、预算、重复次数和计时范围。计时字段的定义见 [result_metrics](experiments/joint_protocol.py)。

| 字段 | 计时范围 |
| --- | --- |
| `mean_epoch_seconds` | 在五轮实验中扣除一轮预热后，第 2～5 轮的平均单轮耗时 |
| `net_seconds` | 作业净耗时，包含首轮及在线更新。资源变化实验按完整八轮比较。 |
| `preparation_plus_net_seconds` | 数据准备耗时与作业净耗时之和 |

对同一任务采用相同计时范围，以对照耗时除以目标耗时计算加速比，跨任务汇总取几何平均。报告动态缓存命中率时，应写明分母为全部冷请求还是实际查询动态缓存的特征行。逻辑写入量和 PCIe 传输量应分别报告。显存统计应区分已分配峰值、已保留峰值与 NVML 采样峰值。显存占用下降本身不能证明端到端训练提速。
