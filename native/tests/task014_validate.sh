#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

BUILD_DIR="${ROOT_DIR}/build"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="${CUDA_HOME}/bin:${PATH}"

echo "========== CONFIGURE =========="

cmake -S "$ROOT_DIR" \
      -B "$BUILD_DIR" \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER="${CUDA_HOME}/bin/nvcc" \
      -DCUDAToolkit_ROOT="${CUDA_HOME}" \
      -DCMAKE_CUDA_ARCHITECTURES=120

echo "========== BUILD =========="

cmake --build "$BUILD_DIR" -j

echo "========== CUDA SMOKE TEST =========="

"$BUILD_DIR/minillm_cli" --smoke

echo "========== CTEST =========="

ctest --test-dir "$BUILD_DIR" \
      --output-on-failure

echo "========== MEMCHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    "$BUILD_DIR/minillm_cli" --smoke

echo "========== RACECHECK =========="

compute-sanitizer \
    --tool racecheck \
    --error-exitcode 1 \
    "$BUILD_DIR/minillm_cli" --smoke

echo "========== SYNCCHECK =========="

compute-sanitizer \
    --tool synccheck \
    --error-exitcode 1 \
    "$BUILD_DIR/minillm_cli" --smoke

echo "========== RUNTIME DEPENDENCIES =========="

ldd "$BUILD_DIR/minillm_cli"

echo "========== ALL CHECKS PASSED =========="
