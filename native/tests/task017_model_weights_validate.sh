#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"

WORK="$(mktemp -d)"

trap 'rm -rf -- "$WORK"' EXIT

EXE="native/build/test_model_weights"

MODEL=".cache/qwen2.5-0.5b-instruct"

echo "========== BUILD =========="

cmake -S native \
      -B native/build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DCUDAToolkit_ROOT="$CUDA_HOME"

cmake --build native/build -j 4

echo "========== MODEL WEIGHT REFERENCE =========="

python3 native/tests/test_model_weights_reference.py "$WORK"

echo "========== SYNTHETIC MEMCHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    "$EXE" \
    "$WORK/tied/config.json" \
    "$WORK/tied/model.safetensors" \
    --check

echo "========== EXCEPTION CLEANUP MEMCHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    "$EXE" \
    "$WORK/invalid/config.json" \
    "$WORK/invalid/wrong_shape.safetensors" \
    --expect-invalid

echo "========== RACE CHECK =========="

compute-sanitizer \
    --tool racecheck \
    --error-exitcode 1 \
    "$EXE" \
    "$WORK/untied/config.json" \
    "$WORK/untied/model.safetensors" \
    --check

echo "========== SYNC CHECK =========="

compute-sanitizer \
    --tool synccheck \
    --error-exitcode 1 \
    "$EXE" \
    "$WORK/tied/config.json" \
    "$WORK/tied/model.safetensors" \
    --check

echo "========== REAL MODEL MEMCHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    "$EXE" \
    "$MODEL/config.json" \
    "$MODEL/model.safetensors" \
    --check

echo "========== RUNTIME DEPENDENCIES =========="

ldd "$EXE" | tee "$WORK/dependencies.txt"

if grep -E 'libtorch|libc10|libpython' "$WORK/dependencies.txt"; then
    echo "[FAIL] Unexpected runtime dependency"
    exit 1
fi

echo "[PASS] No PyTorch or Python runtime dependency"

echo "========== ALL MODEL WEIGHT CHECKS PASSED =========="
