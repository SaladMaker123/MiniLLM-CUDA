#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"

EXE="native/build/test_decode_cached"

echo "========== BUILD =========="

cmake -S native \
      -B native/build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DCUDAToolkit_ROOT="$CUDA_HOME"

cmake --build native/build -j 4

echo "========== CACHED DECODE CORRECTNESS =========="

ctest --test-dir native/build \
      -R '^decode_cached_test$' \
      --output-on-failure -V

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

echo "========== ORIGINAL DECODE REGRESSION =========="

bash native/tests/task016_decode_validate.sh

echo "========== ALL CACHED DECODE CHECKS PASSED =========="
