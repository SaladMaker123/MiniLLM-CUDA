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

BIN="$ROOT/native/build/minillm_infer"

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

cmake --build native/build -j 4

echo "========== CUDA SMOKE =========="

native/build/minillm_cli --smoke

echo "========== CLI HELP =========="

"$BIN" --help

echo "========== CLI REFERENCE =========="

python native/tests/test_cli_reference.py \
    "$BIN" \
    "$MODEL_DIR"

SANITIZER_ARGS=(
    --model-dir "$MODEL_DIR"
    --prompt "What is CUDA?"
    --max-new-tokens 2
    --ignore-eos
    --json
)

export CUDA_MODULE_LOADING=LAZY

echo "========== MEMCHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 99 \
    "$BIN" "${SANITIZER_ARGS[@]}" \
    2>&1 | tee "$WORK_DIR/memcheck.log"

grep -q "ERROR SUMMARY: 0 errors" \
    "$WORK_DIR/memcheck.log"

echo "========== RACECHECK =========="

compute-sanitizer \
    --tool racecheck \
    --force-synchronization-limit 4 \
    --error-exitcode 99 \
    "$BIN" "${SANITIZER_ARGS[@]}" \
    2>&1 | tee "$WORK_DIR/racecheck.log"

grep -q "RACECHECK SUMMARY: 0 hazards" \
    "$WORK_DIR/racecheck.log"

echo "========== SYNCCHECK =========="

compute-sanitizer \
    --tool synccheck \
    --force-synchronization-limit 4 \
    --error-exitcode 99 \
    "$BIN" "${SANITIZER_ARGS[@]}" \
    2>&1 | tee "$WORK_DIR/synccheck.log"

grep -q "ERROR SUMMARY: 0 errors" \
    "$WORK_DIR/synccheck.log"

echo "========== RUNTIME DEPENDENCIES =========="

ldd "$BIN" | tee "$WORK_DIR/ldd.log"

if grep -Ei 'libtorch|libpython|libc10|not found' \
    "$WORK_DIR/ldd.log"; then

    echo "[FAIL] Unexpected runtime dependency"
    exit 1
fi

echo "[PASS] No PyTorch or Python runtime dependency"

echo "========== ENGLISH DEMO =========="

"$BIN" \
    --model-dir "$MODEL_DIR" \
    --prompt "What is CUDA parallel computing?" \
    --max-new-tokens 64

echo "========== CHINESE DEMO =========="

"$BIN" \
    --model-dir "$MODEL_DIR" \
    --prompt "请介绍一下CUDA并行计算。" \
    --max-new-tokens 64

echo "========== ALL NATIVE CLI CHECKS PASSED =========="
