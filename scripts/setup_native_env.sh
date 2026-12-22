#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$ROOT"

if [ ! -f minillm-cuda/.venv/bin/activate ]; then
    echo "[FAIL] Run scripts/setup_env.sh first"
    exit 1
fi

source minillm-cuda/.venv/bin/activate

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CARGO_BUILD_JOBS=4

mkdir -p .cache

echo "========== NLOHMANN JSON =========="

JSON_PREFIX="$ROOT/.cache/nlohmann-json"

JSON_CONFIG="$JSON_PREFIX/share/cmake/nlohmann_json/nlohmann_jsonConfig.cmake"

if [ ! -f "$JSON_CONFIG" ]; then

    if [ ! -d .cache/nlohmann-json-src/.git ]; then

        git clone \
            --depth 1 \
            --branch v3.11.3 \
            https://github.com/nlohmann/json.git \
            .cache/nlohmann-json-src

    fi

    cmake -S .cache/nlohmann-json-src \
        -B .cache/nlohmann-json-build \
        -DJSON_BuildTests=OFF \
        -DJSON_Install=ON \
        -DCMAKE_INSTALL_PREFIX="$JSON_PREFIX"

    cmake --install .cache/nlohmann-json-build

fi

export CMAKE_PREFIX_PATH="$JSON_PREFIX:${CMAKE_PREFIX_PATH:-}"

echo "[PASS] nlohmann-json ready"

echo "========== NATIVE TOKENIZER =========="

bash scripts/setup_native_tokenizer.sh

if [ -f "$HOME/.cargo/env" ]; then
    source "$HOME/.cargo/env"
fi

echo "========== MODEL FILES =========="

MODEL_DIR="$ROOT/.cache/qwen2.5-0.5b-instruct"

FILES=(
    config.json
    generation_config.json
    model.safetensors
    tokenizer.json
    tokenizer_config.json
    vocab.json
    merges.txt
)

NEED_DOWNLOAD=0

for file in "${FILES[@]}"; do

    if [ ! -s "$MODEL_DIR/$file" ]; then
        NEED_DOWNLOAD=1
    fi

done

if [ "$NEED_DOWNLOAD" -eq 1 ]; then

    hf download Qwen/Qwen2.5-0.5B-Instruct \
        "${FILES[@]}" \
        --local-dir "$MODEL_DIR"

fi

for file in "${FILES[@]}"; do
    test -s "$MODEL_DIR/$file"
done

echo "[PASS] Model files ready"

echo "========== NATIVE BUILD =========="

cmake -S native \
    -B native/build \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -Dnlohmann_json_DIR="$(dirname "$JSON_CONFIG")" \
    -DMINILLM_ENABLE_TOKENIZER=ON \
    -DBUILD_TESTING=ON

cmake --build native/build \
    --target minillm_cli minillm_infer \
    -j 4

echo "========== CUDA SMOKE =========="

native/build/minillm_cli --smoke

echo "========== NATIVE CLI =========="

native/build/minillm_infer --help


echo "========== NATIVE TEXT GENERATION SMOKE =========="

SMOKE_JSON="$(native/build/minillm_infer \
    --model-dir "$MODEL_DIR" \
    --prompt "What is CUDA?" \
    --max-new-tokens 2 \
    --ignore-eos \
    --json)"

printf '%s\n' "$SMOKE_JSON"

printf '%s\n' "$SMOKE_JSON" | python -c '
import json
import sys

result = json.load(sys.stdin)

if result["generated_tokens"] != 2 or len(result["output_ids"]) != 2:
    raise SystemExit("[FAIL] Native text generation smoke test")

print("[PASS] Native text generation smoke test")
'

echo "========== RUNTIME DEPENDENCIES =========="

DEPENDENCIES="$(ldd native/build/minillm_infer)"

printf '%s\n' "$DEPENDENCIES"

if grep -Ei 'libtorch|libpython|libc10|not found' <<< "$DEPENDENCIES"; then
    echo "[FAIL] Unexpected runtime dependency"
    exit 1
fi

echo "[PASS] No PyTorch or Python runtime dependency"

echo "========== NATIVE ENVIRONMENT READY =========="
