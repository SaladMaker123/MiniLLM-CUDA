# MiniLLM-CUDA

面向 Qwen2.5 大语言模型推理的 CUDA C++ 算子开发与性能优化项目。

基于 NVIDIA Blackwell GPU，自主实现核心推理算子，
围绕访存效率、线程级并行、Tensor Core、异步流水线、
算子融合及自适应 Kernel 分派进行优化，
完成从独立算子开发到真实模型推理集成的完整工程实践。

## 1. 项目成果

在 RTX 5070 Ti 上完成 Qwen2.5-0.5B-Instruct FP16 推理集成。

相比同环境 Hugging Face + PyTorch SDPA 基线：

- 端到端推理最高加速 2.648×。
- Decode 阶段最高加速 2.671×。
- 首 Token 延迟最高加速 2.331×。
- Batch=1 整体吞吐量最高达到 404.73 tokens/s。
- Batch=4 整体吞吐量达到 1086.93 tokens/s。
- 全部5组端到端性能测试均优于参考基线。

## 2. 实验环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA RTX 5070 Ti |
| 架构 | Blackwell SM120 |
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

## 3. 模型配置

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

Embedding 与 LM Head 共享权重。

## 4. 开发进度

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
| TASK012 | 综合集成与性能分析 | 完成 |
| TASK013 | 工程完善与项目总结 | 待开发 |

## 5. 核心算子性能

测试平台：NVIDIA RTX 5070 Ti。

| 算子 | 主要性能成果 |
|---|---|
| RMSNorm | 相比 PyTorch 最高加速 8.536× |
| SwiGLU | 相比 PyTorch 最高加速 3.223×，相比 FlashInfer 最高加速 1.352× |
| RoPE | 相比 PyTorch 最高加速 13.570×，相比 FlashInfer 最高加速 1.624× |
| Softmax | 相比 PyTorch 最高加速 1.276×，实测带宽 762.41 GB/s |
| GEMV | 相比 cuBLAS 最高加速 1.941×，有效带宽 851.00 GB/s |
| GEMM | 相比 V0 最高加速 26.55×，最高吞吐率 82.49 TFLOPS |
| Prefill Attention | S=4096 时相比 V0 加速约 7.56× |
| Decode Attention | 36组测试均快于 PyTorch SDPA，几何平均加速 1.63× |

以上为独立算子性能，不代表端到端推理加速比。
具体测试形状、缓存条件及计时方式详见对应算子实验报告。

### 5.1 GEMV

采用 Warp 级归约、向量化访存、Split-K 及自适应参数分派。

- 相比初始版本最高加速 190.38×。
- 10组标准测试中，9组快于 cuBLAS。
- LM Head 有效带宽达到 851.00 GB/s。
- NCU 实测 DRAM 吞吐率达到 768.15 GB/s。

### 5.2 GEMM

采用 Tensor Core、模板化分块、Split-K 及自动形状分派。

完成36种模板配置和35组模型矩阵形状的参数搜索。

| 指标 | Warm Event | Warm Graph | Cold Event |
|---|---:|---:|---:|
| 相比 V0 加速中位数 | 3.77× | 4.44× | 2.04× |
| 相比 V0 最高加速 | 18.95× | 26.55× | 8.90× |
| 相对 cuBLAS 性能中位数 | 92.19% | 91.03% | 86.67% |

35组矩阵形状在三种测试模式下均优于 V0。

### 5.3 Prefill Attention

自主实现面向 GQA 的融合式 FlashAttention。

主要优化包括：

- KV Tiling、Online Softmax 与 Causal Mask。
- Warp 级任务划分与共享内存数据复用。
- mma.sync、ldmatrix 与寄存器级数据组织。
- 异步加载、共享内存布局与指令级优化。
- 参数搜索及自动形状分派。

B=1、S=4096、FP16，历史优化实验：

| 指标 | 耗时 |
|---|---:|
| cuBLAS V0 非融合基线 | 3448.992 μs |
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

相对 FlashInfer Native 的吞吐性能约为 92.77%。

### 5.4 Decode Attention

自主实现面向单 Token Decode 的融合式 GQA Attention。

| 版本 | 核心优化 |
|---|---|
| V0 | cuBLAS 非融合基线 |
| V1 | KV Tiling、Online Softmax |
| V2 | Warp Shuffle、128-bit 向量化访存 |
| V3 | Split-KV 并行计算 |
| V4 | Block 内 GQA KV 数据复用 |
| V5 | 增加 Split-KV 并行度 |
| V6 | mma.sync、全组 GQA 数据复用、并行归并 |
| V7 | Tile 对齐的 Split-KV 分段 |
| Tune | 24种参数配置、864组参数搜索 |
| Final | 多版本自动形状分派 |

B=1、S=4096、FP16，同环境最终性能：

| 实现 | Warm Graph | Cold Event |
|---|---:|---:|
| cuBLAS V0 | 15.618 μs | 32.768 μs |
| PyTorch SDPA | 9.932 μs | 18.432 μs |
| FlashInfer TC Native | 4.620 μs | 14.336 μs |
| FlashInfer TC BHSD | 4.622 μs | 14.336 μs |
| 自研 Final | 5.393 μs | 16.384 μs |

Warm Graph 相比 cuBLAS 加速 2.90×，
相比 PyTorch SDPA 加速 1.84×。

Cold Event 相比 cuBLAS 加速 2.00×。

覆盖 B=1、2、4，S=16～8192，共36组标准形状：

| 对比基线 | Warm Graph 优势形状 | 几何平均加速比 |
|---|---:|---:|
| cuBLAS V0 | 35/36 | 1.90× |
| PyTorch SDPA | 36/36 | 1.63× |
| FlashInfer TC Native | 9/36 | 0.88× |
| FlashInfer TC BHSD | 25/36 | 1.54× |

36组 Cold Event 测试均快于 cuBLAS，
几何平均加速比为 1.70×。

FlashInfer Native 使用预先准备的原生布局，
BHSD 测试包含必要的数据布局转换。
FlashInfer CUDA Core 版本因不支持 GQA Group Size=7，
未纳入性能对比。

NCU 分析，B=1、S=4096，第一阶段 Kernel：

| 指标 | V3 | Final |
|---|---:|---:|
| Kernel Duration | 25.92 μs | 8.03 μs |
| Global Load Sectors | 459648 | 69120 |
| Shared Load Bank Conflicts | 114688 | 4 |
| DRAM Throughput | 9.25% | 30.09% |

- 全局加载扇区数减少 84.96%。
- 共享内存加载 Bank 冲突基本消除。
- 第一阶段 Kernel 耗时下降 69.02%。

## 6. 核心优化技术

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

## 7. 完整模型推理集成

实现 Qwen2.5-0.5B-Instruct 完整24层 Transformer 推理。

主要功能：

- 模型权重加载与配置管理。
- 自研 CUDA 算子统一接口。
- Dynamic KV Cache 管理。
- Transformer Decoder Layer。
- 完整 Prefill 与 Decode。
- Greedy Decoding、EOS 提前结束及 Batch 生成。
- 基于矩阵形状的 GEMM/GEMV 自适应调度。

核心线性投影、RMSNorm、RoPE、SwiGLU、
Prefill Attention 和 Decode Attention 使用自研 CUDA 算子。

Embedding、残差连接、Tensor 布局转换及模型调度
使用 PyTorch 基础操作。

## 8. 端到端性能

参考基线：Hugging Face + PyTorch SDPA。

测试条件：

- RTX 5070 Ti，FP16。
- 相同输入 Token、Batch Size 和生成长度。
- Greedy Decoding，关闭 EOS 提前结束。
- 每组预热2次，正式测试3次，取中位数。
- CPU Wall Clock 计时，包含模型调度及 GPU 计算。
- 不使用 CUDA Graph，不进行 L2 Flush。
- 不包含模型加载、Tokenizer 编码及文本解码时间。

### 8.1 TTFT

单位：ms。

| B | S | Hugging Face | MiniLLM | 加速比 |
|---:|---:|---:|---:|---:|
| 1 | 37 | 7.830 | 3.358 | 2.331× |
| 1 | 256 | 7.683 | 5.066 | 1.517× |
| 1 | 1024 | 14.767 | 13.039 | 1.133× |
| 1 | 4096 | 55.642 | 50.702 | 1.097× |
| 4 | 37 | 7.903 | 4.368 | 1.809× |

### 8.2 TPOT

单位：ms/token。

| B | S | Hugging Face | MiniLLM | 加速比 |
|---:|---:|---:|---:|---:|
| 1 | 37 | 6.473 | 2.464 | 2.627× |
| 1 | 256 | 6.600 | 2.475 | 2.666× |
| 1 | 1024 | 6.596 | 2.469 | 2.671× |
| 1 | 4096 | 6.672 | 2.628 | 2.539× |
| 4 | 37 | 6.725 | 3.675 | 1.830× |

### 8.3 总生成延迟

单位：ms。N 表示生成 Token 数量。

| B | S | N | Hugging Face | MiniLLM | 加速比 |
|---:|---:|---:|---:|---:|---:|
| 1 | 37 | 128 | 829.911 | 316.262 | 2.624× |
| 1 | 256 | 128 | 845.723 | 319.411 | 2.648× |
| 1 | 1024 | 128 | 852.505 | 326.636 | 2.610× |
| 1 | 4096 | 32 | 262.483 | 132.182 | 1.986× |
| 4 | 37 | 128 | 861.969 | 471.052 | 1.830× |

### 8.4 整体生成吞吐量

单位：tokens/s。

| B | S | N | Hugging Face | MiniLLM |
|---:|---:|---:|---:|---:|
| 1 | 37 | 128 | 154.23 | 404.73 |
| 1 | 256 | 128 | 151.35 | 400.74 |
| 1 | 1024 | 128 | 150.15 | 391.87 |
| 1 | 4096 | 32 | 121.91 | 242.09 |
| 4 | 37 | 128 | 593.99 | 1086.93 |

### 8.5 峰值显存分配量

单位：GiB。

| B | S | Hugging Face | MiniLLM |
|---:|---:|---:|---:|
| 1 | 37 | 0.939 | 0.932 |
| 1 | 256 | 0.951 | 0.944 |
| 1 | 1024 | 0.984 | 0.980 |
| 1 | 4096 | 1.123 | 1.128 |
| 4 | 37 | 0.947 | 0.939 |

显存数据采用 PyTorch Peak Memory Allocated，
不代表整个 CUDA 进程的全部显存占用。

## 9. 端到端瓶颈定位与集成优化

通过 CUDA Event 对完整模型进行模块级性能分析。

长序列 Prefill 中，MLP 三次 GEMM 为主要计算开销；
Batch=4 Decode 中发现小 M Down Projection 性能不足。

目标矩阵形状：

M=4，N=896，K=4864。

使用全部24层真实模型权重进行专项测试：

| 实现 | 耗时 | 加速比 |
|---|---:|---:|
| 自研 GEMM | 45.295 μs | 1.000× |
| 4次自研 GEMV | 33.743 μs | 1.342× |
| PyTorch Linear | 16.507 μs | 2.744× |

正式模型采用4次自研 GEMV，
PyTorch Linear 仅作为诊断对照组。

最终端到端复测，B=4、S=37、N=128：

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| TPOT | 3.961 ms | 3.675 ms |
| 总生成延迟 | 507.401 ms | 471.052 ms |
| 整体吞吐量 | 1009.06 tokens/s | 1086.93 tokens/s |

总生成延迟降低 7.16%，整体吞吐量提升 7.72%。

由于 PyTorch Profiler 未成功采集 CUDA 活动，
模块级分析采用 CUDA Event。
该测量可能包含调度等待及计时事件开销，
不等同于纯 Kernel 执行时间。

## 10. 正确性验证

独立算子：

- 与 PyTorch、cuBLAS 等参考实现进行数值对比。
- 覆盖常规输入、边界形状、特殊输入和非法输入。
- 验证 CUDA Stream 与 CUDA Graph 兼容性。
- 使用 Compute Sanitizer 检查内存访问、竞争和同步。
- 使用 Nsight Compute 分析访存及计算效率。

完整模型：

- 24层 Transformer 独立数值验证。
- 完整 Prefill 与 Decode 数值验证。
- KV Cache 数值、长度及历史数据验证。
- Token 生成、EOS 和 Batch 生成验证。
- 最终集成版本全部回归测试通过。

| 指标 | 最大相对 L2 误差 |
|---|---:|
| 单层 Transformer 输出 | 1.3079% |
| Prefill 最后一个 Token Logits | 1.3670% |
| Prefill 单 Token Logits | 2.5854% |
| Decode Logits | 1.3477% |
| Decode K Cache | 0.9114% |
| Decode V Cache | 1.8716% |
| 自由生成首次分歧处 Logits | 0.3909% |

Teacher Forcing Decode 测试中，
Top-1 Token 一致率为96/97（98.97%）。

FP16 数值误差可能导致自由生成中的 Token 排名差异，
不保证与 Hugging Face 逐 Token 完全一致。

## 11. 当前局限与后续方向

- 小 M GEMM 与成熟计算库仍存在性能差距。
- 长序列 Prefill 的端到端加速空间有限。
- Dynamic KV Cache 使用动态追加，存在重复数据搬运。
- 完整模型暂未采用 CUDA Graph。
- 暂不支持 Padding 混合长度 Batch 和 Chunked Prefill。
- 完整模型数值回归测试主要覆盖512 Token 以内，
  更长序列已进行性能测试，但仍需扩展数值验证。

项目已完成核心 CUDA 算子开发、参数调优、
独立性能分析、真实模型推理集成和端到端优化。

后续完成工程整理、使用说明和项目总结。
