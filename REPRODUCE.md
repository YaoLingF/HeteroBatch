# 复现指南 | Reproducing HeteroBatch

**发布版验证范围**　已在 CPU 上检查策略更新、实验协议及三种模型的前向和反向传播。在 DGL 1.1.3 和 PyTorch 2.0.1 CPU 环境下，使用相同的小型采样块、权重和随机种子时，三种模型与原封装的输出和参数梯度一致。尚未在发布版上完成全规模 GPU 训练。

以下命令在 Linux 的同一个 Bash 会话中执行，从仓库根目录开始。先跑无需图数据的检查，再选择一张图进行训练。全套对比实验额外依赖外部基线。

## 1. 环境和目录

参考环境为 Python 3.9、PyTorch 2.0.1+cu118、CUDA 11.8、GCC/G++ 11。需要可用的 NVIDIA 驱动、NVML、完整 CUDA Toolkit、CMake、Git、OpenMP 和 Python 开发头文件。训练时进程需能使用 16 个逻辑 CPU，其中最多 14 个用于数据准备。系统默认取可用集合中的前 16 个，也可以用 `GNN_CPU_IDS` 指定 16 个互不相同的逗号分隔编号。

图拓扑和特征会映射到主存并进行锁页注册。请先确认主机内存、锁页支持和磁盘临时空间充足。15 GiB 是持久缓存内容预算，训练张量、目录、工作区及 CUDA 上下文另占显存。小批次诊断仍会加载完整输入图。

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
python -B checks/shared_policy.py
python -B checks/trajectory_policy.py
python -B checks/joint_protocol.py --out "$W/runs/protocol.json"
python -B checks/supplement_protocol.py --out "$W/runs/supplement.json"
```

前两项检查策略与轨迹更新，后两项检查命令生成、配对和计时规则。只运行这些检查时可使用 CPU 版 PyTorch，无需安装 DGL。请为重复测试使用新输出名。

## 2. 自定义 DGL 与 Cython 接口

训练入口调用 [dc_dgl 的 mix 分支](https://github.com/initzhang/dc_dgl/tree/mix) 提供的 `sample_neighbors_with_cache`。以下为源码构建示例，固定到一个包含该接口的上游版本。历史实验的精确构建哈希未在本仓库中锁定。请在训练机上编译，并按上游要求为目标 GPU 选择架构。不要把官方 DGL 和自定义 DGL 安装进同一环境。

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
python -B checks/block_models.py
python -m pip download --only-binary=:all: --no-deps -d "$W/wheels" Cython==0.29.37
bash scripts/python.sh scripts/build_ffi.py --plan
bash scripts/python.sh scripts/build_ffi.py --build --cython-wheel "$W"/wheels/*ython-0.29.37-*.whl
```

构建脚本要求安装包内可以找到 `dgl/libdgl.so`，并将独立的 Cython 接口写入 `$W/resources/.cache/build/dgl-cython-ffi`。切换 Python、DGL 或编译工具链后应使用新的构建目录。`THESISGNN_FFI=installed` 可用于排查接口问题，但会改变运行配置，不能代替基线套件要求的构建清单。C++/CUDA 扩展首次运行时编译，请为首次启动留出时间。

## 3. 从 Twitter-2010 开始

自行从 [LAW Twitter-2010](https://law.di.unimi.it/webdata/twitter-2010/) 取得原图及转置图，遵守数据提供方的使用条件。将 `twitter-2010.graph`、`twitter-2010.properties`、`twitter-2010-t.graph` 和 `twitter-2010-t.properties` 放入 `$W/raw/twitter`。另需 JDK 11 或更新版本，以及 [WebGraph](https://webgraph.di.unimi.it/) 和其依赖的 JAR 文件，示例将这些 JAR 放在 `$W/external/webgraph`。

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

使用全新目录。解码器合并入边与出边并去重。预处理程序选取训练根节点，在 GPU 上预采样三轮，按邻接访问密度重排节点，生成 256 维合成特征、合成标签和三种模型的初始参数。原图、转置图、解码临时文件和重排后数组会同时占用磁盘。Twitter 用于吞吐测试，合成标签不能用于报告真实分类精度。

### 已有预处理数据时

可直接准备 `$THESISGNN_DATA_ROOT/<dataset>.cache/`。支持 `twitter`、`uk` 和 `ogbn-papers100M`。后两种需自行转换，仓库只提供 Twitter 的完整预处理入口。所有数组均为 C 连续的 NumPy 文件，节点重编号必须对拓扑、特征、标签、访问统计和划分同步生效。

| 文件 | 格式及意义 |
| --- | --- |
| `dataset.json` | `features.num_classes` 为类别总数 |
| `rowptr.npy`, `col.npy` | int64 CSC 指针和源节点编号，长度为 N+1 与 E，按目的节点列存储入邻居 |
| `x.npy`, `y.npy` | FP16 特征矩阵 [N,D]、int64 标签 [N] |
| `train_idx.npy` | int64 一维训练节点编号，至少一个完整批次 |
| `nfeat_counts.npy` | N 个预采样特征访问计数，使用有符号整数或浮点数，用于热度排序 |
| `adj_counts.npy` | N 个邻接访问计数，部分外部基线需要 |
| `valid_idx.npy` | ogbn-papers100M 真实标签验证所需的验证节点编号 |

[UK-2006-05](https://law.di.unimi.it/webdata/uk-2006-05/) 使用合成特征及标签进行系统测试。[ogbn-papers100M](https://ogb.stanford.edu/docs/nodeprop/) 使用官方特征、标签与划分。构建双向邻接，按 Twitter 脚本中的预采样方式统计访问频率并重排。对未标记节点使用不参与监督的占位标签。只加载自己生成或可信来源的权重。

## 4. 运行一项训练任务

```bash
DATASET=twitter
MODEL=sage
RUN="$W/runs/$DATASET-$MODEL-$(date +%Y%m%d-%H%M%S)"
bash scripts/python.sh scripts/prepare_run.py --dataset "$DATASET" --out "$RUN" --init-weights
CAP=$(cat "$RUN/ceiling.txt")
bash scripts/python.sh joint.py --dataset "$DATASET" --model "$MODEL" \
    --trace "$RUN/fixed.json" --feature-ceiling-gib "$CAP" \
    --root-seed 160001 --policy-seed 2701 --max-batches 64 --out "$RUN/smoke.json"
```

`prepare_run.py` 检查形状、类型和 CSC 边界，不会完整扫描所有边。`--init-weights` 使用种子 0 生成缺失的权重，保留已有文件。`fixed.json` 固定资源供给，在线策略仍会调整分工。`changing.json` 把 14 核开缓存、2 核关缓存、14 核关缓存、2 核开缓存的顺序重复两次。脚本为标签和最多 2 GiB 的邻接前缀扣除空间，剩余额度按特征行取整。`--feature-ceiling-gib` 应填写计算后的特征上限。

确认 `smoke.json` 顶层和目标 `arms` 的 `status` 均为 `complete` 后运行完整任务。诊断轮次限制了批次数，不参与报告。

```bash
bash scripts/python.sh joint.py --dataset "$DATASET" --model "$MODEL" \
    --trace "$RUN/fixed.json" --feature-ceiling-gib "$CAP" \
    --root-seed 160001 --policy-seed 2701 --out "$RUN/full.json"
python - "$RUN/full.json" <<'PY'
import json, sys
from experiments.joint_protocol import result_metrics
with open(sys.argv[1]) as f:
    print(result_metrics(json.load(f), warmup=1, candidate=True))
PY
```

模型选项为 `sage`、`gcn` 和 `gat`，对应三层 GraphSAGE、GCN 和单头 GAT，隐藏维度分别为 256、16 和 64。默认批大小为 1,024，从根节点向外的扇出为 15、10、5。更换模型或数据集后使用新的 `RUN`，重新计算预算。仅对 `ogbn-papers100M` 使用 `--validate`。

## 5. 分别验证调度、缓存和算子

以下命令沿用第 4 节生成的路径。调度测试使用相同资源序列，比较在线更新、冻结参数、线性置信上界控制与固定分工。缓存对照固定供给与模型，改变共享窗口和写入准入。算子对照固定输入条件，按模型选择实现。

```bash
bash scripts/python.sh adaptive.py --dataset "$DATASET" --model sage \
    --trace "$RUN/changing.json" --feature-ceiling-gib "$CAP" \
    --execution-space shared --lookahead 16 --score-discard 16 \
    --root-seed 245701 --policy-seed 3817 \
    --controllers ppo-resource ppo-resource-frozen linucb-memory fixed-cpu-shared \
    --out "$RUN/schedule.json"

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

`W1` 和 `W16` 表示共享窗口长度。`off` 只用静态缓存，`all` 允许所有候选行参与准入，`future` 根据后续引用门控。同一窗口内对比 `all` 和 `future` 可以考察准入策略。固定供给的显存变化和完整系统的训练加速应分开解释。

准备全部三张图和每种模型的初始参数后，可生成完整消融计划。套件使用固定的 CUDA 路径，在新工作目录中创建指向本机工具链的符号链接。已存在时先核对其目标。

```bash
test -e "$W/external/cuda-11.8-complete" || ln -s "$CUDA_HOME" "$W/external/cuda-11.8-complete"
bash scripts/python.sh -m experiments.chapter_ablation_suite --out "$W/runs/ablation"
```

检查输出目录中的 `protocol.json` 后，再用相同命令加 `--execute` 运行。控制器对照在 UK 和 ogbn-papers100M 上使用 GraphSAGE。缓存和算子对照覆盖三张图。套件会记录运行路径及环境信息，请勿公开上传输出目录。

## 6. 可选的外部基线和扇出对照

独立运行本系统不依赖外部基线。正式对照需要在 `$W` 下另行准备以下环境，完整清单见 [依赖检查](experiments/joint_suite.py)。外部框架、经过适配的第三方代码以及编译产物不随仓库发布。

- `envs/official` 使用官方 DGL 1.1.3+cu118、PyG 2.3.1 与匹配的 torch-sparse、torch-scatter 等扩展。
- `baselines/MorphGL` 需要 [MorphGL](https://github.com/initzhang/MorphGL) 及其中的 DUCATI 组件，需对接 FP16 特征和共享数据格式。`src/readonly_graph.py` 可使用本仓库 `thesisgnn/data/registration.py` 的副本。
- `external/SALIENT_artifact_d89c185` 需要 [SALIENT artifact](https://github.com/MITIBMxGraph/SALIENT_artifact) 的训练入口和已编译的 `native-build/lib/fast_sampler.so`。
- PyG 的特定对照需要 `external/pyg-lib-0.4.0-pt20cu118/extracted` 和外部 `baselines/pyglib_block_adapter.py`，后者需提供 `PyGLibCollate(data, fanouts)`。缺少该适配器时，可先使用 `--baselines dgl-uva dgl-uva-nocache` 生成仅含两种 DGL 对照的主实验计划。

```bash
bash scripts/run_joint_baselines.sh --out "$W/runs/main" --epochs 5 --warmup 1 \
    --cache-gib 15 --native-cpu-queue 48 --repeats 1
bash scripts/python.sh -m experiments.supplement_suite --out "$W/runs/fanout" \
    --datasets uk --cache-gib 15 --cpu-queue 48 --fanout-only
```

上述命令先检查依赖并生成计划，追加 `--execute` 才会训练。扇出对照使用 10、5、5 和 20、10、5，默认扇出从对应主实验获取。若只准备了 Twitter，可为主实验加 `--datasets twitter --models sage`，并把扇出命令的 `uk` 改成 `twitter`。

## 7. 如何读结果

- 五轮固定资源实验中，第 2 至 5 轮的平均单轮时间用于稳态比较。首轮、策略更新和数据准备的计时边界由 `experiments/joint_protocol.py` 定义。报告时区分 `mean_epoch_seconds`、`net_seconds` 与 `preparation_plus_net_seconds`。
- 变化资源实验使用八轮净耗时。加速比按相同任务和计时范围计算对照耗时除以目标耗时，跨任务汇总使用几何平均。分开记录不同的随机种子和重复次数。
- 缓存命中率需注明分母为全部冷请求或实际查询动态缓存的请求。逻辑写入量与 PCIe 传输字节并非同一指标。显存统计应区分分配峰值、保留峰值和 NVML 采样峰值。
- 仅比较已完成且源码未在运行中改变的任务。保留软件版本、设备、预算、预处理方式和输入种子。公开版使用独立的标准 DGL 层封装，原始权重与原始实验输出不在仓库内，无法据此保证逐位一致或复得相同耗时。
