# MiniLLM-CUDA — PyTorch 推理版本

基于 PyTorch 和 Transformers 的 Qwen2.5-0.5B-Instruct FP16 推理实现，
通过 PyTorch C++ Extension 集成自研 CUDA 算子。

该版本同时作为原生 C++ 推理引擎的性能对照后端。

完整项目介绍及最终性能成果见[项目总 README](../README.md)。

## 1. 核心实现

调用链路：

    Python → C++ Binding → CUDA Launcher → CUDA Kernel

- 自研 RMSNorm、SwiGLU、RoPE、Softmax、GEMV、GEMM。
- 自研 Prefill Attention 和 Decode Attention。
- 完整24层 Transformer、GQA、Embedding 及 LM Head。
- Dynamic KV Cache、完整 Prefill / Cached Decode。
- Batch 推理、Greedy Decoding 和 EOS 结束控制。
- CUDA Stream、模板参数调优及 Kernel 形状分派。

PyTorch 负责模型组织与基础 Tensor 操作。
Dynamic KV Cache 在 Decode 阶段通过 torch.cat 追加新 K/V。

原生 C++ 版本进一步使用固定容量 KV Cache 和 Workspace 复用，
减少重复分配与历史数据复制。

## 2. 实验环境

| 项目 | 配置 |
|---|---|
| GPU | RTX 5070 Ti，SM120 |
| CUDA | 13.0 |
| PyTorch | 2.9.1+cu130 |
| Transformers | 4.57.6 |
| FlashInfer | 0.7.6 |
| Nsight Compute | 2025.2.0 |
| 模型 | Qwen2.5-0.5B-Instruct |
| 推理精度 | FP16 |

## 3. 历史性能成果

在此前独立测试环境中，相比 Hugging Face + PyTorch SDPA：

| 指标 | 性能成果 |
|---|---:|
| 端到端最高加速 | 2.648× |
| Decode 最高加速 | 2.671× |
| TTFT 最高加速 | 2.331× |
| Batch=1 最高吞吐量 | 404.73 tokens/s |
| Batch=4 聚合吞吐量 | 1086.93 tokens/s |

该组历史结果与原生 C++ 三后端统一测试属于不同测试环境，
不进行跨环境加速比计算。

历史模型权重版本哈希未记录。

## 4. 正确性与性能验证

- PyTorch、cuBLAS、FlashInfer、OneFlow 参考对比。
- 常规输入、非整除边界、非对齐地址及非法输入验证。
- CUDA Event、CUDA Graph 性能测试。
- Nsight Compute 硬件指标分析。
- Compute Sanitizer 内存访问、数据竞争及同步检查。
- 完整模型、KV Cache 和生成逻辑验证。

各算子优化过程详见 [operators](../operators/)。

实验复现方法详见[实验复现指南](../benchmarks/README.md)。
