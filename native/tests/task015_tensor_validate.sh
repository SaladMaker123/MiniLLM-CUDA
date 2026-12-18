#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="${CUDA_HOME}/bin:${PATH}"

echo "========== BUILD =========="

cmake --build "$BUILD_DIR" -j

echo "========== ALL CTEST =========="

ctest --test-dir "$BUILD_DIR" \
      --output-on-failure -V

echo "========== TENSOR MEMCHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    "$BUILD_DIR/test_tensor"

echo "========== BUFFER MEMCHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    "$BUILD_DIR/test_buffer"

echo "========== CUDA SMOKE MEMCHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    "$BUILD_DIR/minillm_cli" --smoke

echo "========== CUDA SMOKE RACECHECK =========="

compute-sanitizer \
    --tool racecheck \
    --error-exitcode 1 \
    "$BUILD_DIR/minillm_cli" --smoke

echo "========== CUDA SMOKE SYNCCHECK =========="

compute-sanitizer \
    --tool synccheck \
    --error-exitcode 1 \
    "$BUILD_DIR/minillm_cli" --smoke

echo "========== ALL TENSOR CHECKS PASSED =========="
