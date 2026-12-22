#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

ROOT="$PWD"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

if [[ -d "$ROOT/.cache/nlohmann-json" ]]; then
    export CMAKE_PREFIX_PATH="$ROOT/.cache/nlohmann-json:${CMAKE_PREFIX_PATH:-}"
fi

MODEL="${MINILLM_MODEL_DIR:-.cache/qwen2.5-0.5b-instruct}"

EXE="native/build/test_generation"

WORK="$(mktemp -d /tmp/minillm_generation.XXXXXX)"

trap 'rm -rf -- "$WORK"' EXIT

echo "========== BUILD =========="

cmake -S native \
      -B native/build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DCUDAToolkit_ROOT="$CUDA_HOME"

cmake --build native/build -j 4

echo "========== GENERATION CORRECTNESS =========="

ctest --test-dir native/build \
      -R '^native_generation_test$' \
      --output-on-failure -V

echo "========== MODEL REGRESSION =========="

ctest --test-dir native/build \
      -R '^native_model_test$' \
      --output-on-failure

source minillm-cuda/.venv/bin/activate

export PYTHONPATH="$ROOT/minillm-cuda:${PYTHONPATH:-}"
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=4

echo "========== PREPARE REAL PROMPTS =========="

python3 native/tests/test_generation_reference.py \
    --prepare "$WORK" "$MODEL"

echo "========== REAL NATIVE GENERATION =========="

"$EXE" --real "$MODEL" "$WORK"

echo "========== LEGACY GENERATION COMPARISON =========="

python3 native/tests/test_generation_reference.py \
    --compare "$WORK" "$MODEL"

for mode in --quick --full; do

    echo "========== MEMCHECK $mode =========="

    compute-sanitizer \
        --tool memcheck \
        --leak-check full \
        --error-exitcode 1 \
        "$EXE" "$mode"

    echo "========== RACECHECK $mode =========="

    compute-sanitizer \
        --tool racecheck \
        --error-exitcode 1 \
        "$EXE" "$mode"

    echo "========== SYNCCHECK $mode =========="

    compute-sanitizer \
        --tool synccheck \
        --error-exitcode 1 \
        "$EXE" "$mode"

done

echo "========== RUNTIME DEPENDENCIES =========="

ldd "$EXE" | tee "$WORK/dependencies.txt"

if grep -Ei 'lib(torch|c10|python)' \
    "$WORK/dependencies.txt"; then
    echo "[FAIL] Unexpected runtime dependency"
    exit 1
fi

echo "[PASS] No PyTorch or Python runtime dependency"

echo "========== ALL NATIVE GENERATION CHECKS PASSED =========="
