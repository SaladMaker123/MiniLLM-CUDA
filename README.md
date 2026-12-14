# MiniLLM-CUDA

面向大语言模型推理的 CUDA C++ 算子开发与性能优化项目。

基于 NVIDIA Blackwell GPU，自主实现核心推理算子，
完成从 CUDA Kernel 开发、性能优化、参数搜索、
Nsight Compute 分析到 Qwen2.5 完整模型推理集成的工程实践。

## 1. 项目成果

在 RTX 5070 Ti 上实现 Qwen2.5-0.5B-Instruct FP16 推理。

相比同环境 Hugging Face + PyTorch SDPA 基线：

- 端到端推理最高加速 2.648×。
- Decode 阶段最高加速 2.671×。
- TTFT 最高加速 2.331×。
- Batch=1 整体吞吐量最高达到 404.73 tokens/s。
- Batch=4 整体吞吐量达到 1086.93 tokens/s。
- 全部5组端到端性能测试均优于参考基线。

## 2. 实验环境与模型配置

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA RTX 5070 Ti |
| 架构 | Blackwell SM120，70 SM |
| 显存 / L2 Cache | 16 GB / 48 MiB |
| 理论显存带宽 | 896 GB/s |
| CUDA Toolkit | 13.0 |
| Nsight Compute | 2025.2.0 |
| PyTorch | 2.9.1+cu130 |
| Transformers | 4.57.6 |
| FlashInfer | 0.7.6 |
| 编程语言 | CUDA C++、C++17、Python |

| 模型参数 | 配置 |
|---|---|
| 模型 | Qwen2.5-0.5B-Instruct |
| 参数量 | 494M |
| Transformer 层数 | 24 |
| Hidden / Intermediate Size | 896 / 4864 |
| Q Heads / KV Heads | 14 / 2 |
| Head Dimension | 64 |
| Vocabulary Size | 151936 |
| 推理精度 | FP16 |

## 3. 核心算子与性能

| 自研算子 | 主要性能成果 |
|---|---|
| [RMSNorm](operators/rmsnorm/) | 相比 PyTorch 最高加速 8.536× |
| [SwiGLU](operators/swiglu/) | 相比 PyTorch 最高加速 3.223×，相比 FlashInfer 最高加速 1.352× |
| [RoPE](operators/rope/) | 相比 PyTorch 最高加速 13.570×，相比 FlashInfer 最高加速 1.624× |
| [Softmax](operators/softmax/) | 相比 PyTorch 最高加速 1.276×，实测带宽 762.41 GB/s |
| [GEMV](operators/gemv/) | 相比 cuBLAS 最高加速 1.941×，有效带宽 851.00 GB/s |
| [GEMM](operators/gemm/inference/) | 35组矩阵形状的 Warm Event 性能中位数达到 cuBLAS 的 92.19%，最高吞吐率 82.49 TFLOPS |
| [Prefill Attention](operators/prefill_attention/) | B=1、S=4096 时，Warm Graph 性能达到 FlashInfer Native 的 92.77% |
| [Decode Attention](operators/decode_attention/) | 36组 Warm Graph 测试均快于 PyTorch SDPA，几何平均加速 1.63× |

### 重点优化成果

- GEMV：10组标准测试中9组快于 cuBLAS，
  NCU 实测 DRAM 吞吐率达到 768.15 GB/s。
- GEMM：完成36种模板配置、35组模型矩阵形状的参数搜索，
  Warm Event 相对 cuBLAS 性能中位数达到 92.19%。
- Prefill Attention：B=1、S=4096 时，
  Warm Graph 性能达到 FlashInfer Native 的 92.77%。
- Decode Attention：B=1、S=4096 时，
  Warm Graph 相比 cuBLAS V0 加速 2.90×，
  相比 PyTorch SDPA 加速 1.84×。
- Decode Attention NCU 优化：
  全局加载扇区数减少 84.96%，
  共享内存加载 Bank 冲突基本消除，
  第一阶段 Kernel 耗时降低 69.02%。

以上为独立算子性能。
完整优化过程、测试形状及缓存条件详见对应算子目录。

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
| 参数调优 | 模板化配置、参数搜索、自适应 Kernel 分派 |
| 性能分析 | Nsight Compute、CUDA Event、CUDA Graph |
| 工程集成 | PyTorch C++ Extension、CUDA Stream |

## 5. 完整模型推理与性能

实现24层 Transformer、Dynamic KV Cache、
完整 Prefill / Decode、Greedy Decoding 及 EOS 结束控制。

核心线性投影、RMSNorm、RoPE、SwiGLU 和 Attention
使用自研 CUDA 算子，模型组织及基础 Tensor 操作使用 PyTorch。

### 端到端性能

参考基线：Hugging Face + PyTorch SDPA。

下表采用 Hugging Face → MiniLLM-CUDA 的形式展示。

| B | 输入长度 | 生成长度 | TTFT (ms) | TPOT (ms/token) | 吞吐量 (tokens/s) | 总延迟加速比 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 37 | 128 | 7.830 → 3.358 | 6.473 → 2.464 | 154.23 → 404.73 | 2.624× |
| 1 | 256 | 128 | 7.683 → 5.066 | 6.600 → 2.475 | 151.35 → 400.74 | 2.648× |
| 1 | 1024 | 128 | 14.767 → 13.039 | 6.596 → 2.469 | 150.15 → 391.87 | 2.610× |
| 1 | 4096 | 32 | 55.642 → 50.702 | 6.672 → 2.628 | 121.91 → 242.09 | 1.986× |
| 4 | 37 | 128 | 7.903 → 4.368 | 6.725 → 3.675 | 593.99 → 1086.93 | 1.830× |

测试条件：FP16、相同输入、固定生成长度、
2次预热、3次正式测试取中位数。
采用 CPU Wall Clock 计时，不使用 CUDA Graph，
不进行 L2 Flush，不包含模型加载及 Tokenizer 开销。

峰值显存分配量与参考模型基本一致。

### 端到端瓶颈优化

通过 CUDA Event 模块级分析定位小 M GEMM 性能瓶颈。

针对 Batch=4 Decode 的 Down Projection
（M=4，N=896，K=4864），采用4次自研 GEMV 替代 GEMM。

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| 独立算子耗时 | 45.295 μs | 33.743 μs |
| TPOT | 3.961 ms | 3.675 ms |
| 整体吞吐量 | 1009.06 tokens/s | 1086.93 tokens/s |

最终端到端延迟降低 7.16%，吞吐量提升 7.72%。

模块级 CUDA Event 测量包含可能的调度等待，
不等同于纯 Kernel 执行时间。

## 6. 正确性验证

- 与 PyTorch、cuBLAS、Hugging Face 参考实现进行数值对比。
- 覆盖常规输入、边界形状、非法输入及专项测试。
- 验证独立算子的 CUDA Stream 和 CUDA Graph 兼容性。
- 使用 Compute Sanitizer 进行内存访问、竞争及同步检查。
- 完成24层 Transformer、Prefill、Decode、KV Cache 数值验证。
- 完整模型回归测试及中英文推理测试全部通过。

完整模型 Prefill 最后一个 Token 的 Logits
最大相对 L2 误差为 1.3670%，
Decode Logits 最大相对 L2 误差为 1.3477%。

FP16 数值误差可能导致自由生成中的 Token 排名差异，
不保证与 Hugging Face 逐 Token 完全一致。

## 7. 快速开始

### 环境部署

```bash
mkdir -p /workspace
cd /workspace

git clone https://github.com/SaladMaker123/MiniLLM-CUDA.git
cd MiniLLM-CUDA

bash scripts/setup_env.sh --with-ncu
```

### 激活环境

```bash
source minillm-cuda/.venv/bin/activate

export CUDA_HOME=/usr/local/cuda-13.0
export PATH=/opt/nvidia/nsight-compute/2025.2.0:$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST=12.0
export PYTHONPATH="$PWD/minillm-cuda:${PYTHONPATH:-}"
export MAX_JOBS=4
```

### 模型推理

```bash
python -m minillm.infer \
    --prompt "What is CUDA?" \
    --max-new-tokens 128
```

### 实验复现

完整测试指令详见 [Benchmark 复现指南](benchmarks/README.md)。

## 8. 当前局限与后续优化方向

- 部分小 M GEMM 与成熟计算库仍存在性能差距。
- 长序列 Prefill 的相对加速收益较小。
- Dynamic KV Cache 存在重复数据搬运。
- 完整模型尚未引入 CUDA Graph。
- 暂不支持混合长度 Batch 和 Chunked Prefill。
- 完整模型数值测试主要覆盖512 Token 以内，
  更长序列仍需扩展数值验证。
