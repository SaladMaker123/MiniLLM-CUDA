# MiniLLM-CUDA

面向大语言模型推理的 CUDA C++ 算子开发、性能优化与原生推理引擎项目。

基于 NVIDIA Blackwell GPU，自主实现大语言模型核心 CUDA 算子，
完成从 Kernel 开发、性能优化、参数搜索、Nsight Compute 分析，
到独立 C++ 推理引擎的完整工程实践。

## 1. 项目成果

在 NVIDIA RTX 5070 Ti 上实现 Qwen2.5-0.5B-Instruct
完整24层 Transformer FP16 推理。

- 自研 RMSNorm、SwiGLU、RoPE、Softmax、GEMV、GEMM、
  Prefill Attention 和 Decode Attention。
- 实现原生 Tensor、GPU Buffer、CUDA Stream、
  Safetensors 权重加载及模型执行。
- 实现固定容量 KV Cache、Workspace 复用及自回归生成。
- 支持 Batch 推理、Greedy Decoding 和 EOS 结束控制。
- 集成原生 Tokenizer，支持独立 C++ 命令行中英文推理。
- 推理运行时不依赖 Python、PyTorch 或 LibTorch。

在同一测试环境的端到端性能对比中：

- 相比 Hugging Face + PyTorch SDPA，最高加速 9.548×。
- 相比 PyTorch 版 MiniLLM-CUDA，最高加速 3.622×。
- Batch=1 最低 TPOT 达到 2.277 ms/token。
- Batch=1 最高吞吐量达到 438.111 tokens/s。
- Batch=4 最高聚合吞吐量达到 1043.526 tokens/s。

上述加速比包含 CUDA 算子优化与推理运行时优化的综合收益，
适用于本项目的测试环境与统计口径。

## 2. 实验环境与模型配置

### 硬件与软件环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA RTX 5070 Ti |
| GPU 架构 | Blackwell SM120，70 SM |
| 显存 / L2 Cache | 16 GB / 48 MiB |
| 理论显存带宽 | 896 GB/s |
| CUDA Toolkit | 13.0 |
| Nsight Compute | 2025.2.0 |
| PyTorch | 2.9.1+cu130 |
| Transformers | 4.57.6 |
| FlashInfer | 0.7.6 |
| 编程语言 | CUDA C++、C++17、Python |

### 模型配置

| 参数 | 配置 |
|---|---|
| 模型 | Qwen2.5-0.5B-Instruct |
| 参数量 | 494M |
| Transformer 层数 | 24 |
| Hidden Size | 896 |
| Intermediate Size | 4864 |
| Query Heads | 14 |
| KV Heads | 2 |
| Head Dimension | 64 |
| Vocabulary Size | 151936 |
| 推理精度 | FP16 |

## 3. 核心算子与性能

| 自研算子 | 性能成果 |
|---|---|
| [RMSNorm](operators/rmsnorm/) | 相比 PyTorch 最高加速 8.536× |
| [SwiGLU](operators/swiglu/) | 相比 PyTorch 最高加速 3.223×，相比 FlashInfer 最高加速 1.352× |
| [RoPE](operators/rope/) | 相比 PyTorch 最高加速 13.570×，相比 FlashInfer 最高加速 1.624× |
| [Softmax](operators/softmax/) | 相比 PyTorch 最高加速 1.276×，有效带宽 762.41 GB/s |
| [GEMV](operators/gemv/) | 相比 cuBLAS 最高加速 1.941×，有效带宽 851.00 GB/s |
| [GEMM](operators/gemm/inference/) | Warm Event 性能中位数达到 cuBLAS 的 92.19%，最高 82.49 TFLOPS |
| [Prefill Attention](operators/prefill_attention/) | B=1、S=4096 时，Warm Graph 性能达到 FlashInfer Native 的 92.77% |
| [Decode Attention](operators/decode_attention/) | 36组 Warm Graph 测试均快于 PyTorch SDPA，几何平均加速 1.63× |

### 重点优化成果

- GEMV：10组标准测试中9组快于 cuBLAS，
  Nsight Compute 实测 DRAM 吞吐率达到 768.15 GB/s。
- GEMM：完成36种模板配置、35组模型矩阵形状的参数搜索，
  Warm Event 性能中位数达到 cuBLAS 的 92.19%。
- Prefill Attention：实现分块计算与 Online Softmax，
  减少中间 Attention Score 的全局显存访问。
- Decode Attention：B=1、S=4096 时，
  Warm Graph 相比 cuBLAS V0 加速 2.90×，
  相比 PyTorch SDPA 加速 1.84×。
- Decode Attention NCU 分析：
  全局加载扇区数减少 84.96%，
  共享内存加载 Bank 冲突基本消除，
  第一阶段 Kernel 耗时降低 69.02%。

以上均为独立算子性能，具体测试形状、参考实现及缓存条件
详见对应算子目录。

## 4. 核心优化技术

| 优化方向 | 技术实现 |
|---|---|
| 并行归约 | Warp Shuffle、Shared Memory Reduction |
| 访存优化 | 合并访存、128-bit 向量化加载、half2 |
| 数据复用 | Shared Memory Tiling、Register Blocking、GQA KV Reuse |
| Tensor Core | WMMA、mma.sync、ldmatrix |
| 异步流水线 | cp.async、共享内存双缓冲 |
| 共享内存布局 | Padding、XOR Swizzle |
| 算子融合 | Online Softmax、Fused Attention |
| 任务并行 | Split-K、Split-KV、两阶段归并 |
| 数值精度 | FP16 输入、FP32 累加 |
| 参数调优 | 模板化配置、参数搜索、Kernel 分派 |
| 性能分析 | Nsight Compute、CUDA Event、CUDA Graph |
| 运行时优化 | Static KV Cache、Workspace Reuse、CUDA Stream |

## 5. 原生 C++ 推理引擎

在自研 CUDA 算子的基础上，实现独立于 PyTorch 的
C++17 / CUDA 推理运行时。

| 模块 | 功能 |
|---|---|
| Tensor / Buffer | 张量元数据管理、GPU 内存分配与释放 |
| CUDA Stream | GPU 异步任务执行 |
| Model Config | 模型配置解析 |
| Safetensors Reader | 模型权重解析与加载 |
| Linear | GEMM / GEMV 分派及 Bias Add |
| RoPE Table | 旋转位置编码预计算与复用 |
| Static KV Cache | 固定容量 KV Cache、增量写入与跨步复用 |
| Workspace | 中间张量与临时计算空间复用 |
| Decoder Layer | 完整 GQA Attention 与 SwiGLU MLP |
| Model | 24层 Transformer、Embedding、LM Head |
| Generation | Prefill、Cached Decode、Greedy Decoding |
| Tokenizer | 文本编码、解码及 Chat Template |
| CLI | 独立 C++ 命令行文本推理 |

### 推理流程

    Input Text
        ↓
    Tokenizer Encode
        ↓
    Embedding
        ↓
    24 × Transformer Decoder
        ├── RMSNorm
        ├── QKV Projection
        ├── RoPE
        ├── GQA Attention + KV Cache
        ├── Output Projection
        ├── Residual Add
        ├── RMSNorm
        ├── SwiGLU MLP
        └── Residual Add
        ↓
    Final RMSNorm
        ↓
    LM Head
        ↓
    Argmax / Greedy Decoding
        ↓
    Tokenizer Decode
        ↓
    Output Text

### 运行时优化

- 固定容量 KV Cache：提前分配各层 K/V 存储空间，
  避免 Decode 阶段反复扩容和历史 KV 数据复制。
- Workspace 复用：复用 Decoder 各层及各生成步骤的临时显存空间。
- GEMM / GEMV 分派：根据计算形状选择对应线性计算算子。
- RoPE Table：预计算位置编码，减少重复计算。
- 原生生成循环：减少 Python 调度及 PyTorch Dispatcher 开销。

## 6. 端到端推理性能

对比三种推理实现：

- Hugging Face：Transformers + PyTorch SDPA。
- MiniLLM：自研 CUDA 算子 + PyTorch 模型运行时。
- Native：自研 CUDA 算子 + 原生 C++ 推理运行时。

所有数据均来自同一测试服务器上的统一对比实验。

### TTFT：首 Token 延迟

单位：ms，越低越好。

| Batch | 输入长度 | Hugging Face | MiniLLM | Native |
|---:|---:|---:|---:|---:|
| 1 | 37 | 24.989 | 10.086 | 2.936 |
| 1 | 256 | 24.990 | 9.169 | 5.224 |
| 1 | 1024 | 25.351 | 13.453 | 13.378 |
| 1 | 4096 | 56.568 | 50.717 | 51.703 |
| 4 | 37 | 25.407 | 10.576 | 4.524 |

### TPOT：平均每 Token 生成延迟

单位：ms/token，越低越好。

| Batch | 输入长度 | Hugging Face | MiniLLM | Native |
|---:|---:|---:|---:|---:|
| 1 | 37 | 21.767 | 8.259 | 2.277 |
| 1 | 256 | 21.996 | 8.289 | 2.383 |
| 1 | 1024 | 22.028 | 7.986 | 2.428 |
| 1 | 4096 | 21.986 | 7.906 | 2.447 |
| 4 | 37 | 22.590 | 10.749 | 3.827 |

### 整体吞吐量

单位：tokens/s，越高越好。

| Batch | 输入长度 | Hugging Face | MiniLLM | Native |
|---:|---:|---:|---:|---:|
| 1 | 37 | 45.883 | 120.946 | 438.111 |
| 1 | 256 | 45.418 | 120.551 | 415.691 |
| 1 | 1024 | 45.337 | 124.538 | 397.845 |
| 1 | 4096 | 43.348 | 108.170 | 250.855 |
| 4 | 37 | 176.897 | 371.945 | 1043.526 |

### 端到端总延迟加速比

| Batch | 输入长度 | 生成长度 | Native vs HF | Native vs MiniLLM |
|---:|---:|---:|---:|---:|
| 1 | 37 | 128 | 9.548× | 3.622× |
| 1 | 256 | 128 | 9.153× | 3.448× |
| 1 | 1024 | 128 | 8.775× | 3.195× |
| 1 | 4096 | 32 | 5.787× | 2.319× |
| 4 | 37 | 128 | 5.899× | 2.806× |

### 测试条件

- RTX 5070 Ti、FP16、相同模型权重与输入 Token。
- 固定生成长度，2次预热，5次正式测试取中位数。
- CPU Wall Clock 计时，不使用 CUDA Graph。
- 不包含模型加载、Tokenizer 和输入输出的主机与设备间传输。
- Native Session 初始化开销单独统计。

加速比反映当前软硬件环境下算子与运行时的综合性能，
不代表单个 CUDA Kernel 的加速比。

### 显存占用

Native 推理引擎在上述五组测试中的 GPU Tensor
及 Workspace 分配量为 0.925–1.140 GiB。

由于原生运行时与 PyTorch 的显存统计方式不同，
不直接计算两者的显存节省比例。

### PyTorch 集成版本历史成果

在此前独立测试环境中，PyTorch 版 MiniLLM-CUDA
相比 Hugging Face 基线取得：

- 端到端最高加速 2.648×。
- Decode 阶段最高加速 2.671×。
- TTFT 最高加速 2.331×。
- Batch=1 最高吞吐量 404.73 tokens/s。
- Batch=4 最高聚合吞吐量 1086.93 tokens/s。

该组历史结果与 Native 统一对比实验属于不同测试环境，
不进行跨环境加速比计算。

## 7. 正确性验证

- 与 PyTorch、cuBLAS、Hugging Face 参考实现进行数值对比。
- 覆盖常规输入、边界形状、非法输入及专项测试。
- 验证核心算子的 CUDA Stream 和 CUDA Graph 兼容性。
- 使用 Compute Sanitizer 进行内存访问、数据竞争及同步检查。
- 完成 Decoder Layer、完整模型、KV Cache 和 Generation 验证。
- 完成 Tokenizer、Chat Template 及中英文文本推理验证。
- 验证原生推理程序不依赖 Python、PyTorch 或 LibTorch。

FP16 运算中的累积误差可能导致自由生成时的 Token 排名差异，
不保证与 Hugging Face 逐 Token 完全一致。

## 8. 项目范围

当前实现面向单 GPU、固定容量 KV Cache、
等长 Batch 和 FP16 模型推理。

项目重点为 CUDA Kernel 开发、GPU 性能优化及原生推理运行时，
暂不包含分布式推理、Continuous Batching、
Paged Attention 和完整模型级 CUDA Graph。
