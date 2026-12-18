#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

ROOT="$PWD"

echo "========== LEGACY SOURCE STATUS =========="

git diff HEAD --exit-code -- \
    operators \
    minillm-cuda/csrc \
    minillm-cuda/minillm

echo "========== NATIVE REGRESSION =========="

bash native/tests/task015_tensor_reshape_validate.sh

echo "========== PYTORCH ENVIRONMENT =========="

if [ ! -x minillm-cuda/.venv/bin/python ]; then
    echo "PyTorch environment is missing."
    echo "Run scripts/setup_env.sh first."
    exit 1
fi

source minillm-cuda/.venv/bin/activate

export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=12.0
export PYTHONPATH="$ROOT/minillm-cuda:${PYTHONPATH:-}"
export MAX_JOBS=4

python - <<'PY'
import torch
import transformers

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("CUDA:", torch.version.cuda)

assert torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0))

from minillm.extension import get_extension

get_extension()

print("[PASS] Legacy CUDA Extension loaded")
PY

echo "========== LEGACY OPERATOR REGRESSION =========="

(
    cd "$ROOT/minillm-cuda"

    python -m tests.test_rmsnorm --version final

    python -m tests.test_swiglu --version final

    python -m tests.test_rope_final

    python -m tests.test_softmax --version final

    python -m tests.test_gemv_final

    if [ -f "$ROOT/operators/gemm/inference/results/gemm_retest_dispatch.csv" ] &&
       [ -f "$ROOT/operators/gemm/inference/results/gemm_split_dispatch.csv" ]
    then
        python -m tests.test_gemm_final
    else
        echo "Historical GEMM dispatch CSVs unavailable."
        echo "Running GEMM numerical regression instead."

        python - <<'PY'
import torch

from tests.test_gemm_final import verify, make_tensor

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

cases = [
    (M, N, K)
    for M in [1, 37, 128, 256, 512]
    for N, K in [
        (128, 896),
        (896, 896),
        (4864, 896),
        (896, 4864),
    ]
]

cases += [
    (1, 151936, 896),
    (37, 151936, 896),
    (17, 33, 65),
    (65, 257, 129),
    (129, 131, 1025),
]

with torch.inference_mode():
    for M, N, K in cases:
        error = verify(
            make_tensor(M, K),
            make_tensor(N, K)
        )

        print(
            f"[PASS] GEMM {M}x{N}x{K}, "
            f"max_error={error:.6f}"
        )

torch.cuda.synchronize()

print("[PASS] GEMM numerical regression")
PY
    fi

    python -m tests.test_prefill_attention_final

    python -m tests.test_prefill_attention_final_dispatch

    python -m tests.test_prefill_attention_final_special
)

echo "========== DECODE ATTENTION REGRESSION =========="

python tests/test_decode_attention_final.py --mode all

python tests/test_decode_attention_final_boundary.py

echo "========== LEGACY MODEL REGRESSION =========="

python tests/test_model_weights.py
python tests/test_model_ops.py
python tests/test_kv_cache.py
python tests/test_decoder_layer.py
python tests/test_model_prefill.py
python tests/test_model_decode.py
python tests/test_generation.py

echo "========== ALL LEGACY REGRESSION CHECKS PASSED =========="
