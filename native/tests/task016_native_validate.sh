#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"

echo "========== BUILD NATIVE RUNTIME =========="

cmake -S native \
      -B native/build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DCUDAToolkit_ROOT="$CUDA_HOME"

cmake --build native/build -j 4

echo "========== NATIVE PIPELINE =========="

ctest \
    --test-dir native/build \
    -R '^native_pipeline_test$' \
    --output-on-failure \
    -V

echo "========== COMPUTE SANITIZER =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    native/build/test_native_pipeline

compute-sanitizer \
    --tool racecheck \
    --error-exitcode 1 \
    native/build/test_native_pipeline

compute-sanitizer \
    --tool synccheck \
    --error-exitcode 1 \
    native/build/test_native_pipeline

echo "========== RUNTIME DEPENDENCIES =========="

DEPS="$(ldd native/build/test_native_pipeline)"

printf '%s\n' "$DEPS"

if grep -Ei 'lib(torch|c10|python)' <<<"$DEPS"; then
    echo "Unexpected PyTorch dependency"
    exit 1
fi

echo "========== LEGACY SOURCE STATUS =========="

git diff HEAD --exit-code -- \
    operators \
    minillm-cuda/csrc \
    minillm-cuda/minillm

echo "========== ALL NATIVE PIPELINE CHECKS PASSED =========="
