#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"

EXE="native/build/test_decoder_layer_workspace"

echo "========== BUILD =========="

cmake -S native \
      -B native/build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DCUDAToolkit_ROOT="$CUDA_HOME"

cmake --build native/build -j 4

echo "========== FULL CORRECTNESS =========="

ctest --test-dir native/build \
      -R '^decoder_layer_workspace_test$' \
      --output-on-failure -V

echo "========== RELATED REGRESSION =========="

ctest --test-dir native/build \
      -R '^(linear_test|decode_attention_test)$' \
      --output-on-failure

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

echo "========== ALL DECODER LAYER WORKSPACE CHECKS PASSED =========="
