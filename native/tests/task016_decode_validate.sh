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

echo "========== PREFILL REGRESSION =========="

native/build/test_prefill_attention --quick

echo "========== NATIVE DECODE TEST =========="

FIXTURES="$(mktemp -d /tmp/minillm_decode.XXXXXX)"

trap 'rm -rf "$FIXTURES"' EXIT

native/build/test_decode_attention \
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
            native/build/test_decode_attention \
            "--$mode"
    done
done

echo "========== MEMORY LEAK CHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    native/build/test_decode_attention \
    --quick

echo "========== RUNTIME DEPENDENCIES =========="

DEPS="$(ldd native/build/test_decode_attention)"

printf '%s\n' "$DEPS"

if grep -Ei 'lib(torch|c10|python)' <<<"$DEPS"; then
    echo "Unexpected PyTorch dependency"
    exit 1
fi

echo "========== LEGACY DECODE COMPARISON =========="

source minillm-cuda/.venv/bin/activate

export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=4
export PYTHONPATH="$ROOT/minillm-cuda:${PYTHONPATH:-}"

python - "$FIXTURES" <<'PY'
import sys
import math
from pathlib import Path

import torch

from minillm.extension import decode_attention_final

torch.backends.cuda.matmul.allow_tf32 = False

root = Path(sys.argv[1])

# 独立推导原版必要的 Split-KV 数量
def expected_splits(b, hq, hkv, s):
    if hq != 14 or hkv != 2 or b not in (1, 2, 4):
        return 16

    if b == 1:
        if s <= 32:
            return 0
        if s <= 256:
            return 16
        if 2048 <= s <= 4096:
            return 64
        if s <= 1024:
            return 32
        if s <= 4096:
            return 64
        return 128

    if b == 2:
        if s <= 48:
            return 0
        if s <= 512:
            return 16
        if s <= 2048:
            return 32
        return 64

    if s <= 48:
        return 0
    if s <= 1024:
        return 16
    return 32

# FP32 Attention 参考实现
def reference(q, k, v):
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

    weights = torch.softmax(
        scores, dim=-1
    )

    return torch.matmul(
        weights, v
    ).half()

passed = 0

with torch.inference_mode():
    for line in (root / "manifest.txt").read_text().splitlines():
        b, hq, hkv, s, workspace, name = line.split()

        b, hq, hkv, s, workspace = map(
            int, (b, hq, hkv, s, workspace)
        )

        splits = expected_splits(
            b, hq, hkv, s
        )

        expected_workspace = (
            b * hq * splits * 66 * 4
        )

        assert workspace == expected_workspace, (
            name,
            workspace,
            expected_workspace
        )

        def read(suffix, shape):
            return torch.from_file(
                str(root / f"{name}_{suffix}.bin"),
                shared=False,
                size=math.prod(shape),
                dtype=torch.float16
            ).reshape(shape).cuda()

        Q = read("q", (b, hq, 1, 64))
        K = read("k", (b, hkv, s, 64))
        V = read("v", (b, hkv, s, 64))
        O = read("o", (b, hq, 1, 64))

        legacy = decode_attention_final(
            Q, K, V
        )

        # 与旧版最终算子完全一致
        torch.testing.assert_close(
            O,
            legacy,
            atol=0,
            rtol=0
        )

        # 与 FP32 参考计算对照
        ref = reference(Q, K, V)

        torch.testing.assert_close(
            O,
            ref,
            atol=2e-3,
            rtol=5e-3
        )

        legacy_error = (
            O.float() - legacy.float()
        ).abs().max().item()

        fp32_error = (
            O.float() - ref.float()
        ).abs().max().item()

        print(
            f"[PASS] {name}, "
            f"splits={splits}, "
            f"workspace={workspace}, "
            f"legacy_error={legacy_error:.8f}, "
            f"fp32_error={fp32_error:.8f}"
        )

        passed += 1

assert passed == 105

print(f"[PASS] Workspace comparison: {passed} cases")
print(f"[PASS] Legacy comparison: {passed} cases")
print(f"[PASS] FP32 reference: {passed} cases")
PY

echo "========== ALL NATIVE DECODE CHECKS PASSED =========="
