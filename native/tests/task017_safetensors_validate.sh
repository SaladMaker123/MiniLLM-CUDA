#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"

echo "========== BUILD =========="

cmake -S native \
      -B native/build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DCUDAToolkit_ROOT="$CUDA_HOME"

cmake --build native/build -j 4

echo "========== MODEL CONFIG REGRESSION =========="

native/build/test_model_config \
    .cache/qwen2.5-0.5b-instruct/config.json

echo "========== SAFETENSORS REFERENCE =========="

python3 native/tests/test_safetensors_reference.py

echo "========== ALL SAFETENSORS CHECKS PASSED =========="
