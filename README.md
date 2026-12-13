# MiniLLM-CUDA

面向 Qwen2.5 大语言模型推理的 CUDA C++ 算子开发与性能优化项目。

基于 NVIDIA Blackwell GPU，自主实现高性能 CUDA 算子，
围绕显存访问效率、线程级并行、Tensor Core、
异步流水线及自适应 Kernel 分派进行优化，
逐步完成从独立算子开发到真实模型推理集成的完整工程实践。

## 1. 实验环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti |
| 架构 | Blackwell（SM120） |
| SM 数量 | 70 |
| 显存容量 | 16 GB |
| L2 Cache | 48 MiB |
| 理论显存带宽 | 896 GB/s |
| CUDA Toolkit | 13.0 |
| Nsight Compute | 2025.2.0 |
| PyTorch | 2.9.1+cu130 |
| Transformers | 4.57.6 |
| FlashInfer | 0.7.6 |
| 编程语言 | CUDA C++、C++17、Python |

## 2. 模型配置

| 参数 | 配置 |
|---|---|
| 模型 | Qwen2.5-0.5B-Instruct |
| 参数量 | 494M |
| Transformer 层数 | 24 |
| Hidden Size | 896 |
| Intermediate Size | 4864 |
| Attention Heads | 14 |
| KV Heads | 2 |
| GQA Group Size | 7 |
| Head Dimension | 64 |
| Vocabulary Size | 151936 |
| 推理精度 | FP16 |

## 3. 开发进度

| 任务 | 开发内容 | 状态 |
|---|---|---|
| TASK001 | 开发环境部署 | 完成 |
| TASK002 | 原始模型推理基线 | 完成 |
| TASK003 | PyTorch CUDA 扩展 | 完成 |
| [TASK004](operators/rmsnorm/) | RMSNorm | 完成 |
| [TASK005](operators/swiglu/) | SwiGLU | 完成 |
| [TASK006](operators/rope/) | RoPE | 完成 |
| [TASK007](operators/softmax/) | Softmax | 完成 |
| [TASK008](operators/gemv/) | GEMV | 完成 |
| [TASK009](operators/gemm/inference/) | GEMM 模型适配 | 完成 |
| [TASK010](operators/prefill_attention/) | Prefill Attention | 完成 |
| [TASK011](operators/decode_attention/) | Decode Attention | 完成 |
| TASK012 | 综合集成与性能分析 | 待开发 |
| TASK013 | 工程完善与项目总结 | 待开发 |

## 4. 核心算子性能

测试平台：NVIDIA RTX 5070 Ti。

| 算子 | 主要性能成果 |
|---|---|
| RMSNorm | 相比 PyTorch 最高加速 8.536× |
| SwiGLU | 相比 PyTorch 最高加速 3.223×，相比 FlashInfer 最高加速 1.352× |
| RoPE | 相比 PyTorch 最高加速 13.570×，相比 FlashInfer 最高加速 1.624× |
| Softmax | 相比 PyTorch 最高加速 1.276×，实测显存带宽 762.41 GB/s |
| GEMV | 相比 cuBLAS 最高加速 1.941×，有效带宽达到 851.00 GB/s |
| GEMM | 相比 V0 最高加速 26.55×，最高吞吐率 82.49 TFLOPS |
| Prefill Attention | S=4096 时，相比 V0 加速约 7.56× |
| Decode Attention | 36 组测试均快于 PyTorch SDPA，几何平均加速 1.63× |

各项数据采用对应算子正式实验结果，
具体测试形状、计时方式及缓存条件详见算子实验报告。

以上为独立算子性能，不代表端到端模型推理加速比。

### 4.1 GEMV 性能

面向单 Token Decode 场景，
通过 Warp 级归约、向量化访存及自适应参数分派优化计算。

- 相比初始版本最高加速 190.38×。
- 10 组标准测试中，9 组快于 cuBLAS。
- LM Head 有效带宽达到 851.00 GB/s。
- NCU 实测 DRAM 吞吐率达到 768.15 GB/s。

### 4.2 GEMM 性能

面向多 Token Prefill 场景，
采用 Tensor Core、模板化分块、Split-K 及自动形状分派。

完成 36 种模板配置、35 组模型矩阵形状的参数搜索，
并针对小矩阵及长 K 场景进行专项优化。

| 指标 | Warm Event | Warm Graph | Cold Event |
|---|---:|---:|---:|
| 相比 V0 加速中位数 | 3.77× | 4.44× | 2.04× |
| 相比 V0 最高加速 | 18.95× | 26.55× | 8.90× |
| 相对 cuBLAS 性能中位数 | 92.19% | 91.03% | 86.67% |

35 组矩阵形状在三种测试模式下均优于 V0。

### 4.3 Prefill Attention 性能

自主实现面向 GQA 的融合式 FlashAttention，
支持 Causal Mask、Online Softmax、Tensor Core 计算及自动参数分派。

主要优化技术：

- KV Tiling 与 Online Softmax，避免完整 Attention Score 矩阵的显存读写。
- Warp 级任务划分与共享内存数据复用。
- mma.sync、ldmatrix 与寄存器级数据组织。
- 异步加载、共享内存布局及指令级优化。
- 针对不同序列长度进行参数调优与自动分派。

B=1、S=4096、FP16，历史优化实验结果：

| 指标 | 耗时 |
|---|---:|
| V0 cuBLAS 非融合基线 | 3448.992 μs |
| 优化后 Warm Graph | 456.352 μs |
| 优化后 Cold Event | 460.800 μs |
| Warm Graph 加速比 | 7.56× |

成熟算子同环境对比：

| 实现 | Warm Graph |
|---|---:|
| 自研 Final | 460.512 μs |
| PyTorch SDPA | 425.728 μs |
| FlashInfer Native | 427.232 μs |
| FlashInfer BHSD | 450.256 μs |

Final 性能接近成熟 Attention 算子，
相对 FlashInfer Native 的吞吐性能约为 92.77%。

### 4.4 Decode Attention 性能

自主实现面向单 Token Decode 的融合式 GQA Attention，
完成 V0～V7、参数搜索及 Final 自动形状分派。

主要优化路线：

| 版本 | 核心优化 |
|---|---|
| V0 | cuBLAS 非融合基线 |
| V1 | KV Tiling、Online Softmax |
| V2 | Warp Shuffle、128-bit 向量化访存 |
| V3 | Split-KV 并行计算 |
| V4 | Block 内 GQA KV 数据复用 |
| V5 | 增加 Split-KV 并行度 |
| V6 | mma.sync Tensor Core、全组 GQA 数据复用、并行归并 |
| V7 | Tile 对齐的 Split-KV 分段 |
| Tune | 24 种参数配置、864 组参数搜索 |
| Final | 多版本自动形状分派 |

#### 最终性能对比

B=1、S=4096、FP16，同环境统一测试：

| 实现 | Warm Graph | Cold Event |
|---|---:|---:|
| cuBLAS V0 | 15.618 μs | 32.768 μs |
| PyTorch SDPA | 9.932 μs | 18.432 μs |
| FlashInfer TC Native | 4.620 μs | 14.336 μs |
| FlashInfer TC BHSD | 4.622 μs | 14.336 μs |
| 自研 Final | 5.393 μs | 16.384 μs |

- Warm Graph 相比 cuBLAS 加速 2.90×。
- Warm Graph 相比 PyTorch SDPA 加速 1.84×。
- Cold Event 相比 cuBLAS 加速 2.00×。
- 相比 FlashInfer TC Native，耗时高约 16.74%。

#### 多形状综合性能

覆盖 Batch Size=1、2、4，
序列长度 S=16～8192，共 36 组标准测试形状。

| 对比基线 | Warm Graph 优势形状 | 几何平均加速比 |
|---|---:|---:|
| cuBLAS V0 | 35/36 | 1.90× |
| PyTorch SDPA | 36/36 | 1.63× |
| FlashInfer TC Native | 9/36 | 0.88× |
| FlashInfer TC BHSD | 25/36 | 1.54× |

36 组形状的 Cold Event 耗时均低于 cuBLAS，
几何平均加速比为 1.70×。

FlashInfer Native 使用预先准备的原生数据布局，
BHSD 测试包含必要的数据布局转换开销。

FlashInfer CUDA Core 版本因不支持 GQA Group Size=7，
未纳入性能对比。

#### NCU 优化成果

B=1、S=4096，第一阶段 Kernel：

| 指标 | V3 | Final |
|---|---:|---:|
| Kernel Duration | 25.92 μs | 8.03 μs |
| Global Load Sectors | 459648 | 69120 |
| Shared Load Bank Conflicts | 114688 | 4 |
| DRAM Throughput | 9.25% | 30.09% |

- 全局加载扇区数减少 84.96%。
- 共享内存加载 Bank 冲突基本消除。
- 第一阶段 Kernel 耗时下降 69.02%。

## 5. 核心优化技术

| 优化方向 | 技术实现 |
|---|---|
| 并行归约 | Shared Memory Reduction、Warp Shuffle |
| 访存优化 | 合并访存、128-bit 向量化加载、half2 |
| 数据复用 | Shared Memory Cache、Register Blocking、GQA KV Reuse |
| Tensor Core | mma.sync、ldmatrix |
| 异步流水线 | cp.async、共享内存双缓冲 |
| 共享内存布局 | Padding、XOR Swizzle |
| 算子融合 | Online Softmax、Fused Attention |
| 任务并行 | Split-K、Split-KV、并行归并 |
| 数值精度 | FP16 输入、FP32 累加 |
| 参数调优 | Block Size、Warp Tile、Vector Width、Split-K、Split-KV |
| 自适应分派 | 根据输入形状选择 Kernel 与模板参数 |
| 性能分析 | Nsight Compute、CUDA Event、CUDA Graph |
| 工程集成 | PyTorch C++ Extension、CUDA Stream |

## 6. 正确性与性能验证

建立统一的算子验证体系：

- 与 PyTorch、cuBLAS 等参考实现进行数值正确性对比。
- 覆盖常规输入、边界形状、特殊输入及非对齐地址。
- 验证 CUDA Stream 与 CUDA Graph 兼容性。
- 使用 Compute Sanitizer 检查内存访问、共享内存竞争及同步问题。
- 使用 Warm Event、Warm Graph、Cold Event 评估不同缓存条件下的性能。
- 使用 Nsight Compute 分析访存效率、SM 占用率、指令发射及 Bank 冲突。

保留各阶段优化版本源码及正式实验结论，
根据实际测试结果选择后续优化基线。

## 7. 原始模型推理基线

测试模型：Qwen2.5-0.5B-Instruct。

FP16，Batch Size=1，输入 37 Token，
固定生成 128 Token。

| 性能指标 | 基线结果 |
|---|---:|
| TTFT（首词元延迟） | 24.751 ms |
| TPOT（每输出词元耗时） | 22.311 ms/token |
| 总生成延迟 | 2.859 s |
| 整体吞吐量 | 44.785 tokens/s |
| 解码吞吐量 | 44.829 tokens/s |
| 峰值显存分配量 | 0.943 GiB |

## 8. 后续计划

当前已完成全部规划中的核心推理算子开发、
正确性验证、参数调优及独立性能分析。

下一阶段将完成自研 CUDA 算子与 Qwen2.5 模型的集成，
建立完整 Prefill 和 Decode 推理流程，
评估首词元延迟、逐词元生成延迟、
推理吞吐量及显存占用。

最终形成从 CUDA Kernel 开发、
性能优化到真实大语言模型推理应用的完整工程项目。