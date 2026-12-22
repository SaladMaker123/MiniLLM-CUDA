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
export CARGO_BUILD_JOBS=4

if [ -d "$ROOT/.cache/nlohmann-json" ]; then
    export CMAKE_PREFIX_PATH="$ROOT/.cache/nlohmann-json:${CMAKE_PREFIX_PATH:-}"
fi

MODEL_DIR="$ROOT/.cache/qwen2.5-0.5b-instruct"

WORK_DIR="$(mktemp -d)"

trap 'rm -rf "$WORK_DIR"' EXIT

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

cmake --build native/build \
    --target test_tokenizer \
    -j 4

echo "========== PYTHON REFERENCE =========="

python native/tests/test_tokenizer_reference.py \
    "$MODEL_DIR" \
    "$WORK_DIR/reference.json"

echo "========== NATIVE TOKENIZER =========="

native/build/test_tokenizer \
    "$MODEL_DIR/tokenizer.json" \
    "$WORK_DIR/reference.json"

echo "========== RUNTIME DEPENDENCIES =========="

ldd native/build/test_tokenizer \
    | tee "$WORK_DIR/ldd.log"

if grep -Ei 'libtorch|libpython|libc10' "$WORK_DIR/ldd.log"; then
    echo "[FAIL] Unexpected runtime dependency"
    exit 1
fi

echo "[PASS] No PyTorch or Python runtime dependency"

echo "========== ALL NATIVE TOKENIZER CHECKS PASSED =========="
