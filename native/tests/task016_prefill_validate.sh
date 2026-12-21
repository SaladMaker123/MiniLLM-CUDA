#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

ROOT="$PWD"

export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

echo "========== CONFIGURE AND BUILD =========="

cmake -S native \
      -B native/build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DCUDAToolkit_ROOT="$CUDA_HOME"

cmake --build native/build -j 4

echo "========== CUDA SMOKE TEST =========="

ctest \
    --test-dir native/build \
    -R '^cuda_smoke_test$' \
    --output-on-failure

echo "========== NATIVE PREFILL TEST =========="

FIXTURES="$(mktemp -d /tmp/minillm_prefill.XXXXXX)"

trap 'rm -rf "$FIXTURES"' EXIT

native/build/test_prefill_attention \
    --dump "$FIXTURES"

echo "========== COMPUTE SANITIZER =========="

for tool in memcheck racecheck synccheck
do
    for mode in quick special
    do
        echo "========== $tool / $mode =========="

        compute-sanitizer \
            --tool "$tool" \
            --error-exitcode 1 \
            native/build/test_prefill_attention \
            "--$mode"
    done
done

echo "========== MEMORY LEAK CHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    native/build/test_prefill_attention \
    --quick

echo "========== RUNTIME DEPENDENCIES =========="

DEPS="$(ldd native/build/test_prefill_attention)"

printf '%s\n' "$DEPS"

if grep -Ei 'lib(torch|c10|python)' <<<"$DEPS"; then
    echo "Unexpected PyTorch dependency"
    exit 1
fi

echo "========== NUMERICAL COMPARISON =========="

source minillm-cuda/.venv/bin/activate

export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=4
export PYTHONPATH="$ROOT/minillm-cuda:${PYTHONPATH:-}"

python - "$FIXTURES" <<'PY'
import sys
import math
from pathlib import Path

import torch

from minillm.extension import prefill_attention_final

torch.backends.cuda.matmul.allow_tf32 = False

root = Path(sys.argv[1])

def reference(q, k, v, causal):
    group_size = q.size(1) // k.size(1)

    q = q.float()

    k = k.float().repeat_interleave(
        group_size, dim=1
    )

    v = v.float().repeat_interleave(
        group_size, dim=1
    )

    scores = torch.matmul(
        q,
        k.transpose(-1, -2)
    ) * 0.125

    if causal:
        s = q.size(2)

        mask = torch.ones(
            (s, s),
            dtype=torch.bool,
            device=q.device
        ).triu(1)

        scores.masked_fill_(
            mask,
            float("-inf")
        )

    probabilities = torch.softmax(
        scores, dim=-1
    )

    return torch.matmul(
        probabilities, v
    )

passed = 0

with torch.inference_mode():
    for line in (root / "manifest.txt").read_text().splitlines():
        b, hq, hkv, s, causal, name = line.split()

        b, hq, hkv, s, causal = map(
            int, (b, hq, hkv, s, causal)
        )

        causal = bool(causal)

        def read(suffix, shape):
            return torch.from_file(
                str(root / f"{name}_{suffix}.bin"),
                shared=False,
                size=math.prod(shape),
                dtype=torch.float16
            ).reshape(shape).cuda()

        Q = read("q", (b, hq, s, 64))
        K = read("k", (b, hkv, s, 64))
        V = read("v", (b, hkv, s, 64))
        O = read("o", (b, hq, s, 64))

        legacy = prefill_attention_final(
            Q, K, V, causal
        )

        # 检查迁移前后的输出是否完全一致
        torch.testing.assert_close(
            O,
            legacy,
            atol=0,
            rtol=0
        )

        # 独立 FP32 Attention 参考实现
        ref = reference(Q, K, V, causal)

        torch.testing.assert_close(
            O.float(),
            ref,
            atol=2e-3,
            rtol=2e-3
        )

        legacy_error = (
            O.float() - legacy.float()
        ).abs().max().item()

        reference_error = (
            O.float() - ref
        ).abs().max().item()

        print(
            f"[PASS] {name}, "
            f"legacy_error={legacy_error:.8f}, "
            f"fp32_error={reference_error:.8f}"
        )

        passed += 1

assert passed == 49

print(f"[PASS] Legacy comparison: {passed} cases")
print(f"[PASS] FP32 reference: {passed} cases")
PY

echo "========== ALL NATIVE PREFILL CHECKS PASSED =========="
