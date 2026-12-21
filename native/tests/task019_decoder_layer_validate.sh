#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

ROOT="$PWD"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

EXE="native/build/test_decoder_layer"

MODEL="${MINILLM_MODEL_DIR:-.cache/qwen2.5-0.5b-instruct}"

WORK="$(mktemp -d /tmp/minillm_layer.XXXXXX)"

trap 'rm -rf -- "$WORK"' EXIT

test -f "$MODEL/config.json"
test -f "$MODEL/model.safetensors"

echo "========== BUILD =========="

cmake -S native \
      -B native/build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DCUDAToolkit_ROOT="$CUDA_HOME"

cmake --build native/build -j 4

echo "========== NATIVE CORRECTNESS =========="

ctest --test-dir native/build \
      -R '^decoder_layer_test$' \
      --output-on-failure -V

echo "========== RELATED REGRESSION =========="

ctest --test-dir native/build \
      -R '^(linear_test|decoder_layer_workspace_test)$' \
      --output-on-failure

echo "========== REAL MODEL DECODER LAYER =========="

"$EXE" --real \
    "$MODEL/config.json" \
    "$MODEL/model.safetensors" \
    "$WORK"

echo "========== LEGACY PYTHON COMPARISON =========="

if [[ -f minillm-cuda/.venv/bin/activate ]]; then
    source minillm-cuda/.venv/bin/activate
elif [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi

export PYTHONPATH="$ROOT/minillm-cuda:${PYTHONPATH:-}"
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=4

python3 native/tests/test_decoder_layer_reference.py \
    "$WORK" "$MODEL"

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

echo "========== ALL DECODER LAYER CHECKS PASSED =========="
