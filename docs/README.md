# HeteroBatch · Repository map / 仓库导览

| Language / 语言 | Overview / 项目简介 | Reproduction / 复现指南 |
| --- | --- | --- |
| English | [README](../README.md) | [Environment](REPRODUCE.en.md#environment) · [Training](REPRODUCE.en.md#training) · [Comparisons](REPRODUCE.en.md#comparisons) · [Metrics](REPRODUCE.en.md#metrics) |
| 简体中文 | [项目简介](README.zh-CN.md) | [环境配置](../REPRODUCE.md#environment) · [单项训练](../REPRODUCE.md#training) · [对照实验](../REPRODUCE.md#comparisons) · [指标说明](../REPRODUCE.md#metrics) |

## Follow a batch / 追踪一个批次

| Stage / 阶段 | Source / 源码 | What to look for / 阅读重点 |
| --- | --- | --- |
| Launch / 启动 | [joint.py](../joint.py) · [adaptive.py](../adaptive.py) → [adaptive CLI](../thesisgnn/cli/adaptive.py) | Shared argument parser, different defaults / 共用参数解析器，默认配置不同 |
| Input / 输入 | [Twitter](../scripts/twitter/) → [prepare_run.py](../scripts/prepare_run.py) → [dataset.py](../thesisgnn/data/dataset.py) | Convert raw files, check arrays, load the graph / 转换原图、检查数组、加载拓扑 |
| Sampling / 采样 | [CPU](../thesisgnn/sampling/keyed.py) · [GPU](../thesisgnn/sampling/gpu.py) | Shared sampling keys and GPU adjacency caching / 采样键共享与 GPU 邻接缓存 |
| Feature reads / 特征读取 | [Routing](../thesisgnn/supply/routing.py) · [Cache](../thesisgnn/supply/joint.py) | Row assignment and cache partitioning / 特征行分配与缓存分区 |
| Delivery / 数据供给 | [Pipeline](../thesisgnn/runtime/pipeline.py) · [Joint runtime](../thesisgnn/runtime/joint.py) | Batch readiness and ordered training / 批次就绪与按序训练 |
| Scheduling / 调度 | [Controllers](../thesisgnn/scheduling/adaptive_controls.py) · [PPO](../thesisgnn/scheduling/trajectory_ppo.py) | Actions, observations and policy updates / 动作、观测与策略更新 |
| Training / 训练 | [Models](../thesisgnn/models/) · [Operators](../thesisgnn/compute/) · [Kernels](../thesisgnn/kernels/) | DGL layers, model-specific paths and native code / DGL 层、模型专用路径与底层算子 |

## Select an experiment / 选择实验

| Goal / 目标 | Entry / 入口 | Analysis / 分析 |
| --- | --- | --- |
| Single mechanism / 单项机制 | [chapters.py](../chapters.py) · [CLI](../thesisgnn/cli/chapters.py) | [Fixed-supply runtime](../thesisgnn/runtime/continual.py) |
| Matched ablations / 配对消融 | [chapter_ablation_suite.py](../experiments/chapter_ablation_suite.py) | [chapter_ablation_summary.py](../experiments/chapter_ablation_summary.py) |
| Main comparison / 主实验 | [run_joint_baselines.sh](../scripts/run_joint_baselines.sh) → [joint_suite.py](../experiments/joint_suite.py) | [summarize_joint.py](../experiments/summarize_joint.py) |
| Fanout / 扇出 | [supplement_suite.py](../experiments/supplement_suite.py) | [summarize_supplement.py](../experiments/summarize_supplement.py) |

[Checks](../checks/) include both CPU and GPU tests. [Configs](../configs/) contains example resource traces. For a real workload, use the traces generated for its cache budget.

[检查目录](../checks/)同时包含 CPU 和 GPU 测试。[配置目录](../configs/)提供资源变化示例。正式运行时，请使用根据当前数据集和缓存预算生成的资源轨迹。

## Paths that matter / 路径依赖

- [environment.sh](../scripts/environment.sh) and [paths.py](../thesisgnn/paths.py) resolve external resources. [python.sh](../scripts/python.sh) changes to the checkout root before starting Python. Pass absolute paths for external inputs and outputs.
- [source_hashes](../thesisgnn/utils/common.py) and [freeze](../experiments/joint_suite.py) preserve relative paths in experiment snapshots. [build_ffi.py](../scripts/build_ffi.py) also checks files under [third_party](../third_party/). See [notices](../THIRD_PARTY_NOTICES.txt).

启动脚本会先切换到源码根目录，外部输入和输出建议使用绝对路径。实验快照保留源码的相对路径，接口构建还会核对第三方文件。请将工作目录与源码目录分开。

```text
$THESISGNN_WORKSPACE_ROOT/
├── envs/              morph/ · official/
├── datasets/prepared/ <dataset>.cache/
├── resources/         checkpoints/initial/ · .cache/build/
├── external/          CUDA · DGL · SALIENT
├── baselines/         MorphGL · PyG adapter
├── src/               readonly_graph.py
└── runs/              traces · logs · summaries
```
