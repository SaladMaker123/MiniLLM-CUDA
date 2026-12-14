# MiniLLM-CUDA 实验复现指南

## 1. 实验环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA RTX 5070 Ti |
| 架构 | Blackwell SM120 |
| CUDA Toolkit | 13.0 |
| Nsight Compute | 2025.2.0 |
| PyTorch | 2.9.1+cu130 |
| Transformers | 4.57.6 |
| FlashInfer | 0.7.6 |
| 模型 | Qwen2.5-0.5B-Instruct |
| 精度 | FP16 |

## 2. 环境部署

新 GPU 实例执行：

```bash
mkdir -p /workspace
cd /workspace

git clone https://github.com/SaladMaker123/MiniLLM-CUDA.git

cd MiniLLM-CUDA

bash scripts/setup_env.sh --with-ncu --pause-auto-updates
```

激活运行环境：

```bash
cd /workspace/MiniLLM-CUDA

source minillm-cuda/.venv/bin/activate

export CUDA_HOME=/usr/local/cuda-13.0
export PATH=/opt/nvidia/nsight-compute/2025.2.0:$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST=12.0
export PYTHONPATH="$PWD/minillm-cuda:${PYTHONPATH:-}"
export MAX_JOBS=4
```

首次运行需要下载模型权重并编译 CUDA Extension。

## 3. 模型推理

```bash
python -m minillm.infer \
    --prompt "What is CUDA?" \
    --max-new-tokens 128
```

固定长度生成：

```bash
python -m minillm.infer \
    --prompt "What is CUDA?" \
    --max-new-tokens 128 \
    --ignore-eos
```

## 4. 完整模型正确性验证

```bash
(
set -e

python tests/test_model_weights.py
python tests/test_model_ops.py
python tests/test_kv_cache.py
python tests/test_decoder_layer.py
python tests/test_model_prefill.py
python tests/test_model_decode.py
python tests/test_generation.py
)
```

验证内容包括模型权重、算子接口、KV Cache、
24层 Transformer、完整 Prefill、完整 Decode、
Greedy Decoding、EOS 和 Batch 生成。

## 5. 端到端性能测试

参考基线为 Hugging Face + PyTorch SDPA。

### 测试形状

| Batch | Prompt Length | New Tokens |
|---:|---:|---:|
| 1 | 37 | 128 |
| 1 | 256 | 128 |
| 1 | 1024 | 128 |
| 1 | 4096 | 32 |
| 4 | 37 | 128 |

### 测试条件

- 使用相同随机种子及输入 Token。
- 每组预热2次，正式测试3次，取中位数。
- 固定生成长度，关闭 EOS 提前结束。
- 两个模型分别在独立进程中运行。
- 不使用 CUDA Graph，不进行 L2 Flush。
- 使用 CPU Wall Clock 统计端到端延迟。
- 不包含模型加载、Tokenizer 编码及文本解码时间。

### 执行指令

```bash
python benchmarks/benchmark_end_to_end.py \
    --backend hf \
    --warmup 2 \
    --repeat 3

python benchmarks/benchmark_end_to_end.py \
    --backend minillm \
    --warmup 2 \
    --repeat 3

python benchmarks/benchmark_end_to_end.py \
    --backend compare
```

默认结果目录：

```text
results/task012/end_to_end/
```

重复运行会覆盖对应的 CSV 文件。
如需保留历史结果，请提前备份。

### 性能指标

- TTFT：首 Token 延迟。
- TPOT：后续每 Token 平均生成延迟。
- Total Latency：总生成延迟。
- Throughput：整体生成吞吐量。
- Decode Throughput：解码吞吐量。
- Peak Memory Allocated：PyTorch 峰值显存分配量。

生成 N 个 Token 时，执行一次 Prefill 和 N-1 次 Decode。

多 Batch 吞吐量统计所有样本的生成 Token 总数。

## 6. 模块级性能分析

优先尝试 PyTorch Profiler：

```bash
python benchmarks/profile_end_to_end.py
```

如果当前环境无法采集 CUDA 活动，
使用 CUDA Event 备用分析方案：

```bash
python benchmarks/profile_end_to_end_events.py
```

分析对象包括线性投影、Attention、RMSNorm、
RoPE、SwiGLU、KV Cache 更新及其他模型模块。

默认结果目录：

```text
results/task012/profile/
```

CUDA Event 模块级测量可能包含调度等待与计时开销，
不能直接等同于纯 Kernel 执行时间。

正式端到端性能以独立 Benchmark 结果为准。

## 7. 小 M GEMM 专项测试

目标矩阵形状：

M=4，N=896，K=4864。

对比自研 GEMM、4次自研 GEMV 和 PyTorch Linear。

```bash
python benchmarks/benchmark_small_m.py
```

默认结果目录：

```text
results/task012/small_m/
```

注意：正式模型已经集成 Batch=4 Decode 的 GEMV 调度优化。

如需严格复现原始三方案 A/B 实验，
应使用 TASK012 优化前的 decoder_layer.py，
避免最终调度逻辑影响实验基线。

## 8. 独立 CUDA 算子测试

各算子的优化版本、正确性测试、Benchmark、
Compute Sanitizer 和 Nsight Compute 分析方法，
详见 operators/ 下对应算子的实验文档。

## 9. 实验结果管理

所有运行日志、CSV、NCU 报告、压缩包及编译产物
仅保留在本地，不提交 GitHub。

正式性能数据记录于项目 README.md
及各算子实验文档。

实际性能可能受到 GPU 时钟、驱动版本、
温度及运行环境影响。
