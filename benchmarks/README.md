# MiniLLM-CUDA 实验复现指南

完整项目介绍及正式性能数据见[项目总 README](../README.md)。

## 1. 实验环境

| 项目 | 配置 |
|---|---|
| 系统 | Ubuntu 22.04 / 24.04，systemd |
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

环境脚本适用于已正确安装 NVIDIA 驱动的 RTX 50 系列 Ubuntu 实例，
需要 root 权限及依赖下载网络。

    mkdir -p /workspace
    cd /workspace

    git clone https://github.com/SaladMaker123/MiniLLM-CUDA.git
    cd MiniLLM-CUDA

    bash scripts/setup_env.sh --with-ncu --pause-auto-updates
    bash scripts/setup_native_env.sh

基础环境脚本负责 CUDA、编译工具和 Python 实验依赖安装。

原生环境脚本负责 JSON 库、Tokenizer、模型下载、
原生推理程序构建和运行验证。

--pause-auto-updates 会停用自动更新定时器，
避免实验期间意外更新软件包。
应根据机器维护计划恢复自动更新。

若 APT 正在执行安装，脚本会安全退出，
不会强制终止正在运行的软件包管理进程。

新终端中从项目根目录激活实验环境：

    source minillm-cuda/.venv/bin/activate

    export CUDA_HOME=/usr/local/cuda-13.0
    export PATH=/opt/nvidia/nsight-compute/2025.2.0:$CUDA_HOME/bin:$PATH
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
    export TORCH_CUDA_ARCH_LIST=12.0
    export PYTHONPATH="$PWD/minillm-cuda:${PYTHONPATH:-}"
    export MAX_JOBS=4
    export CARGO_BUILD_JOBS=4

    if [ -f "$HOME/.cargo/env" ]; then
        source "$HOME/.cargo/env"
    fi

模型权重目录：

    .cache/qwen2.5-0.5b-instruct/

原生构建目录：

    native/build/

原生推理程序构建完成后不依赖 Python 运行时。
Python 环境用于参考实现、正确性验证及性能实验。

历史模型权重 revision 未记录。
严格复现时应记录实际模型版本及 CPU、GPU、驱动环境。

## 3. 原生 C++ 推理

英文推理：

    native/build/minillm_infer \
        --model-dir .cache/qwen2.5-0.5b-instruct \
        --prompt "What is CUDA?" \
        --max-new-tokens 128

中文推理：

    native/build/minillm_infer \
        --model-dir .cache/qwen2.5-0.5b-instruct \
        --prompt "请介绍一下GPU并行计算。" \
        --max-new-tokens 128

默认使用 Chat Template 和 EOS 结束控制。

- --ignore-eos：固定生成长度。
- --raw：原始文本续写。
- --json：输出 Token ID 及 KV Cache 统计。
- --help：查看完整参数。

当生成长度为正数时，KV Cache 最小容量为输入 Token 数
加生成 Token 数减一。超过容量的生成请求会被拒绝。

## 4. PyTorch 版本推理

    python -m minillm.infer \
        --prompt "What is CUDA?" \
        --max-new-tokens 128

首次运行可能下载模型权重并编译 CUDA Extension。

## 5. 正确性验证

### 原生核心测试

    cmake --build native/build -j 4
    ctest --test-dir native/build --output-on-failure

真实权重、Tokenizer、KV Cache 等需要额外输入的测试，
通过 native/tests/ 中相应专项脚本执行。

完整模型及文本生成专项验证：

    (
        set -e
        bash native/tests/task020_model_validate.sh
        bash native/tests/task020_generation_validate.sh
        bash native/tests/task021_tokenizer_validate.sh
        bash native/tests/task021_cli_validate.sh
    )

覆盖真实模型数值对比、生成回归、Tokenizer、
Compute Sanitizer 及原生运行时依赖验证。

### PyTorch 版本正确性验证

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

## 6. 三后端统一性能测试

- Hugging Face + PyTorch SDPA。
- 自研 CUDA 算子 + PyTorch Runtime。
- 自研 CUDA 算子 + Native C++ Runtime。

统一测试入口：

    bash native/tests/task022_benchmark.sh

该脚本自动完成构建、Model / Generation 正确性回归、
Compute Sanitizer、统一输入生成及三个后端的性能对比。

### 测试形状

| Batch | Prompt Length | New Tokens |
|---:|---:|---:|
| 1 | 37 | 128 |
| 1 | 256 | 128 |
| 1 | 1024 | 128 |
| 1 | 4096 | 32 |
| 4 | 37 | 128 |

### 测试条件

- 相同模型权重、FP16、相同输入 Token。
- 2次预热，5次正式测试取中位数。
- 固定生成长度，关闭 EOS 提前结束。
- 三个后端分别在独立进程中运行。
- CPU Wall Clock 计时。
- 不使用 CUDA Graph，不主动清理 L2 Cache。
- 不包含模型加载、Tokenizer 和输入输出主机设备间传输。
- Native Session / Workspace 初始化开销单独统计。
- PyTorch 后端的 Dynamic KV Cache 创建与更新
  包含在正式推理时间中。

### 性能指标

- TTFT：首 Token 延迟。
- TPOT：其余 N-1 个 Token 的平均生成延迟。
- Total Latency：总生成延迟。
- Throughput：整体生成吞吐量。
- Decode Throughput：解码吞吐量。

Batch 吞吐量统计全部样本生成的 Token 数量。

HF 与 MiniLLM 使用 PyTorch 峰值显存分配量。
Native 使用跟踪到的 GPU Tensor 与 Workspace 分配量。

由于显存统计口径不同，不直接计算跨后端显存节省比例。

测试结果包含 CUDA 算子与推理运行时的综合收益，
不能直接视为单个 Kernel 的加速比。

### 实验结果

结果保存在脚本输出的 results/ 下带时间戳的目录。

主要文件：

- comparison.txt：最终性能对比。
- comparison.csv：详细加速比。
- summary.csv：各后端性能汇总。
- 各后端原始性能数据。
- GPU 信息及运行时依赖信息。

## 7. 历史 PyTorch 性能测试

历史双后端实验：

    (
        set -e
        python benchmarks/benchmark_end_to_end.py --backend hf --warmup 2 --repeat 3
        python benchmarks/benchmark_end_to_end.py --backend minillm --warmup 2 --repeat 3
        python benchmarks/benchmark_end_to_end.py --backend compare
    )

历史实验与最终三后端实验属于不同测试环境，
不进行跨环境加速比计算。

历史脚本的固定输出目录可能被覆盖，
需要保留实验数据时应提前备份。

## 8. 模块级性能分析

PyTorch Profiler：

    python benchmarks/profile_end_to_end.py

CUDA Event 模块级分析：

    python benchmarks/profile_end_to_end_events.py

小 M GEMM 专项分析：

    python benchmarks/benchmark_small_m.py

CUDA Event 模块级测量可能包含调度等待，
不能直接等同于纯 Kernel 执行时间。

独立 CUDA 算子的正确性测试、Benchmark、
Compute Sanitizer 和 Nsight Compute 分析方法，
详见 [operators](../operators/) 对应目录。

## 9. 实验结果管理

模型权重、日志、CSV、NCU 报告、压缩包及构建产物
仅保留在本地，不提交 GitHub。

正式性能成果记录于项目总 README 及各算子文档。

实际性能可能受到 CPU 调度、GPU 时钟、驱动版本
及运行环境影响。
