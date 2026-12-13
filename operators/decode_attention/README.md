# TASK011：Decode Attention CUDA 优化

## 1. 任务目标

面向 Qwen2.5-0.5B-Instruct 的单 Token Decode 场景，
自主实现融合式 GQA Attention，通过 Split-KV、
KV 数据复用、Tensor Core 及自适应 Kernel 分派降低推理延迟。

## 2. 实验配置

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA RTX 5070 Ti（SM120） |
| CUDA Toolkit | 13.0 |
| Nsight Compute | 2025.2.0 |
| Q Heads / KV Heads | 14 / 2 |
| Head Dimension | 64 |
| GQA Group Size | 7 |
| 数据精度 | FP16 |
| 累加精度 | FP32 |
| Batch Size | 1、2、4 |
| Sequence Length | 16～8192 |

输入输出采用 BHSD 布局：

- Q：[B, H_Q, 1, D]
- K、V：[B, H_KV, S, D]
- O：[B, H_Q, 1, D]

## 3. 优化路线

| 版本 | 核心优化 |
|---|---|
| V0 | cuBLAS 非融合基线 |
| V1 | KV Tiling、Online Softmax |
| V2 | Warp Shuffle、128-bit 向量化访存 |
| V3 | Split-KV，提升 Block 并行度 |
| V4 | 两个 Q Head 共享 KV 数据 |
| V5 | 增加 Split-KV，恢复并行度 |
| V6 | mma.sync Tensor Core、全组 GQA 复用、Padding、并行归并 |
| V7 | Tile 对齐分段，减少无效计算 |
| Tune | 24 种模板配置、864 组参数搜索 |
| Final | 根据输入形状自动分派 Kernel |

V1、V2 受 Block 并行度限制，长序列性能较低。
V3 通过 Split-KV 解决并行度不足问题。
V4、V5 在数据复用与并行度之间取得平衡。
V6 引入 Tensor Core，显著减少计算和访存指令。
V7 保留为调优候选方案，不直接替代 V6。

## 4. Benchmark 性能

### 各版本性能

B=1、S=4096、FP16，单位：μs。

| 版本 | Warm Graph | Cold Event |
|---|---:|---:|
| V0 | 15.535 | 31.744 |
| V1 | 276.152 | 485.376 |
| V2 | 234.390 | 473.088 |
| V3 | 13.789 | 34.816 |
| V4 | 12.819 | 26.624 |
| V5 | 10.787 | 20.480 |
| V6 | 5.365 | 16.384 |
| V7 | 5.392 | 16.384 |
| Final | 5.393 | 16.384 |

### 成熟算子对比

B=1、S=4096，同环境统一复测，单位：μs。

| 实现 | Warm Graph | Cold Event |
|---|---:|---:|
| cuBLAS | 15.618 | 32.768 |
| PyTorch SDPA | 9.932 | 18.432 |
| FlashInfer TC Native | 4.620 | 14.336 |
| FlashInfer TC BHSD | 4.622 | 14.336 |
| Final | 5.393 | 16.384 |

### 多形状综合性能

覆盖 36 组标准输入形状，Warm Graph 测试。

| 对比基线 | 优势形状 | 几何平均加速比 |
|---|---:|---:|
| cuBLAS | 35/36 | 1.90× |
| PyTorch SDPA | 36/36 | 1.63× |
| FlashInfer TC Native | 9/36 | 0.88× |
| FlashInfer TC BHSD | 25/36 | 1.54× |

Cold Event 测试中，36 组形状均快于 cuBLAS，
几何平均加速比为 1.70×。

FlashInfer Native 使用预先准备的原生数据布局，
BHSD 测试包含必要的数据布局转换开销。

Cold Event 使用 256 MiB Buffer 清理 L2 Cache。

## 5. NCU 性能分析

B=1、S=4096，第一阶段 Kernel。

| 指标 | V3 | V4 | V5 | V6 | Final |
|---|---:|---:|---:|---:|---:|
| Block 数量 | 224 | 128 | 256 | 128 | 128 |
| Kernel Duration（μs） | 25.92 | 18.27 | 12.83 | 7.87 | 8.03 |
| Global Load Sectors | 459648 | 263040 | 263936 | 69120 | 69120 |
| Achieved Occupancy | 25.80% | 14.73% | 29.51% | 14.44% | 15.34% |
| DRAM Throughput | 9.25% | 13.15% | 18.74% | 30.48% | 30.09% |

主要优化成果：

- V4 通过 GQA 复用减少约 42.77% 的全局加载扇区。
- V5 将实际占用率由 14.73% 提升至 29.51%。
- V6 相比 V5 减少 78.64% 的执行指令。
- Final 相比 V3 减少 84.96% 的全局加载扇区。
- 共享内存加载 Bank 冲突由 114688 降至 4。

当前主要瓶颈为并行度、访存等待及 Split-KV 归并开销。

## 6. 参数调优与正确性验证

搜索参数：

- SPLIT_KV：16、32、64、128。
- REDUCE_BLOCK_SIZE：64、128、256。
- KV 分段方式：行数分段、Tile 对齐分段。

完成 24 种配置、864 组正确性测试及性能搜索。

Final 根据 Batch 和序列长度自动选择 V2、V3、V6
或 Tune 实现，并通过常规输入、特殊输入、非法输入、
180 组分发边界测试、CUDA Stream、CUDA Graph
及 Compute Sanitizer 检查。

## 7. 实验结论

B=1、S=4096 时，Final Warm Graph 耗时为 5.393 μs。

- 相比 cuBLAS 加速 2.90×。
- 相比 PyTorch SDPA 加速 1.84×。
- 相比 FlashInfer TC Native，耗时高 16.74%。
- 全部 36 组测试形状均快于 PyTorch SDPA。

完成 Decode Attention 独立算子开发与性能优化，
保留全部实验版本，后续用于 Qwen2.5 模型推理集成。