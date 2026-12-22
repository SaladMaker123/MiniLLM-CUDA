#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

cd "$ROOT"

if [ -f "$HOME/.cargo/env" ]; then
    source "$HOME/.cargo/env"
fi

source minillm-cuda/.venv/bin/activate

export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export PYTHONPATH="$ROOT/minillm-cuda:${PYTHONPATH:-}"
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=4
export CARGO_BUILD_JOBS=4

if [ -d "$ROOT/.cache/nlohmann-json" ]; then
    export CMAKE_PREFIX_PATH="$ROOT/.cache/nlohmann-json:${CMAKE_PREFIX_PATH:-}"
fi

MODEL_DIR="$ROOT/.cache/qwen2.5-0.5b-instruct"

RESULT_DIR="$ROOT/results/task022/$(date -u +%Y%m%d_%H%M%S)"

mkdir -p "$RESULT_DIR"

WARMUP=2
REPEAT=5

echo "========== GPU INFORMATION =========="

nvidia-smi | tee "$RESULT_DIR/gpu_info.txt"

echo "========== BUILD =========="

cmake -S native \
    -B native/build \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DMINILLM_ENABLE_TOKENIZER=ON \
    -DBUILD_TESTING=ON

cmake --build native/build -j 4

echo "========== CORRECTNESS REGRESSION =========="

ctest --test-dir native/build \
    -R '^(native_generation_test|native_model_test)$' \
    --output-on-failure

echo "========== COMPUTE SANITIZER =========="

for mode in --quick --full; do

    echo "========== MEMCHECK $mode =========="

    CUDA_MODULE_LOADING=LAZY \
    compute-sanitizer \
        --tool memcheck \
        --leak-check full \
        --error-exitcode 99 \
        native/build/test_generation "$mode"

    echo "========== RACECHECK $mode =========="

    CUDA_MODULE_LOADING=LAZY \
    compute-sanitizer \
        --tool racecheck \
        --force-synchronization-limit 4 \
        --error-exitcode 99 \
        native/build/test_generation "$mode"

    echo "========== SYNCCHECK $mode =========="

    CUDA_MODULE_LOADING=LAZY \
    compute-sanitizer \
        --tool synccheck \
        --error-exitcode 99 \
        native/build/test_generation "$mode"

done

echo "========== PREPARE IDENTICAL INPUTS =========="

python benchmarks/benchmark_native_compare.py \
    --backend prepare \
    --model-dir "$MODEL_DIR" \
    --result-dir "$RESULT_DIR"

echo "========== HUGGING FACE BENCHMARK =========="

python -u benchmarks/benchmark_native_compare.py \
    --backend hf \
    --model-dir "$MODEL_DIR" \
    --result-dir "$RESULT_DIR" \
    --warmup "$WARMUP" \
    --repeat "$REPEAT"

echo "========== MINILLM PYTORCH BENCHMARK =========="

python -u benchmarks/benchmark_native_compare.py \
    --backend minillm \
    --model-dir "$MODEL_DIR" \
    --result-dir "$RESULT_DIR" \
    --warmup "$WARMUP" \
    --repeat "$REPEAT"

echo "========== NATIVE C++ BENCHMARK =========="

native/build/benchmark_native_generation \
    "$MODEL_DIR" \
    "$RESULT_DIR/inputs" \
    "$RESULT_DIR/native_raw.csv" \
    "$WARMUP" \
    "$REPEAT"

echo "========== GENERATE COMPARISON =========="

python benchmarks/benchmark_native_compare.py \
    --backend compare \
    --model-dir "$MODEL_DIR" \
    --result-dir "$RESULT_DIR" \
    --repeat "$REPEAT" \
    | tee "$RESULT_DIR/comparison.txt"

echo "========== NATIVE RUNTIME DEPENDENCIES =========="

ldd native/build/benchmark_native_generation \
    | tee "$RESULT_DIR/dependencies.txt"

if grep -Ei 'libtorch|libpython|libc10|not found' \
    "$RESULT_DIR/dependencies.txt"; then

    echo "[FAIL] Unexpected runtime dependency"
    exit 1

fi

echo "[PASS] No PyTorch or Python runtime dependency"

echo "========== ALL TASK022 CHECKS COMPLETED =========="

echo "Result directory: $RESULT_DIR"
