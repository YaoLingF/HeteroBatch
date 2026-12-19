# HeteroBatch

[English](../README.md) · **简体中文**　|　[复现指南](../REPRODUCE.md) · [仓库导览](README.md)

**面向单 GPU 图神经网络训练的异步采样与特征供给**

HeteroBatch 将图拓扑和节点特征存放在主存中，支持 GraphSAGE、GCN 和单头 GAT 的采样式训练。系统按两种粒度分配任务。每个批次由 CPU 或 GPU 完成邻居采样，批内的特征读取任务则可以按行分配给两者。

## 从哪里开始

| 目标 | 建议入口 |
| --- | --- |
| 在 CPU 上检查调度逻辑 | 克隆仓库后，运行下方两项检查 |
| 训练一个模型 | [配置 CUDA 环境](../REPRODUCE.md#environment)，再[准备图数据](../REPRODUCE.md#data) |
| 比较调度策略或算子实现 | [运行机制对照实验](../REPRODUCE.md#comparisons) |
| 比较外部系统或采样扇出 | [核对额外依赖](../REPRODUCE.md#baselines) |

## 无需图数据的快速检查

在已有 Python、NumPy 和 PyTorch 的 Bash 环境中运行。两项检查都支持 CPU 版 PyTorch。已有源码时，从仓库根目录开始，跳过前两行。

```bash
git clone https://github.com/YaoLingF/HeteroBatch.git
cd HeteroBatch
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -B checks/shared_policy.py
python -B checks/trajectory_policy.py
```

两项检查都应输出包含 `"status": "passed"` 的 JSON，覆盖调度动作、轨迹回放和策略更新。若环境中已有 DGL，还可运行 `python -B checks/block_models.py`，用内存中的小图检查三种模型。

## 系统如何处理一个批次

1. **并发准备多个批次。** CPU 采样器分块预取邻接数据，在分配局部节点编号时同步判断静态缓存是否命中。GPU 采样器可从显存读取已缓存的邻接前缀，并从主存读取其余拓扑。有限数量的缓冲槽位允许各批次乱序就绪，模型参数仍按预定顺序更新。
2. **分配特征读取任务。** 对于未命中 GPU 静态缓存的特征行，CPU 可以先将其收集到锁页缓冲区，再通过 DMA 批量传输。GPU 也可以通过统一虚拟寻址（UVA）直接读取主存。系统根据节点编号所在的位置选择读取路径，减少编号的跨设备传输。
3. **跨批次复用特征。** CPU 采样器可在短窗口内共享随机键。系统统计已采样、尚未消费的批次对特征行的剩余引用，据此决定是否写入动态缓存。写入时机取决于首层算子何时完成对原始特征的读取。
4. **按模型优化计算与显存使用。** GraphSAGE 可直接聚合来自多个存储位置的特征。GCN 在独占输入缓冲区时可执行原位归一化。单头 GAT 可融合逐边注意力得分计算与归一化，同时保留原生加权聚合算子。

系统还支持基于近端策略优化（PPO）的在线调度。调度器根据资源条件调整采样分工、特征读取路径和 CPU 线程配额。切换分工时保留在途任务，并以控制窗口末段的批次完成间隔评价新分工。

## 运行入口

| 入口 | 用途 |
| --- | --- |
| [joint.py](../joint.py) | 联合启用在线调度、特征复用和模型算子优化 |
| [adaptive.py](../adaptive.py) | 在相同的 CPU 核数与特征缓存容量变化轨迹下比较调度策略 |
| [chapters.py](../chapters.py) | 固定数据供给方式，比较缓存策略、算子实现或模型精度 |

请从仓库根目录运行。启动脚本使用 `thesisgnn` 包，并按源码目录定位本地扩展。具体依赖见[仓库导览](README.md)。

完整训练需要 Linux、16 个可用逻辑 CPU、NVIDIA GPU 和[自定义 DGL](https://github.com/initzhang/dc_dgl/tree/mix)。官方 DGL 缺少训练入口调用的缓存采样接口。[复现指南](../REPRODUCE.md)分别说明了 CPU 检查、GPU 训练和已验证的范围。

仓库不包含数据集、权重、编译产物、原始测量记录或论文。发布版使用标准 DGL 层重新封装三种模型，来源与实现差异见[第三方声明](../THIRD_PARTY_NOTICES.txt)。
