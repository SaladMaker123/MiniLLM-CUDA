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

echo "========== GEMV REGRESSION =========="

native/build/test_gemv --quick

echo "========== NATIVE GEMM TEST =========="

FIXTURES="$(mktemp -d /tmp/minillm_gemm.XXXXXX)"

trap 'rm -rf "$FIXTURES"' EXIT

native/build/test_gemm --dump "$FIXTURES"

echo "========== COMPUTE SANITIZER =========="

for tool in memcheck racecheck synccheck
do
    for mode in quick special
    do
        echo "========== $tool / $mode =========="

        compute-sanitizer \
            --tool "$tool" \
            --error-exitcode 1 \
            native/build/test_gemm \
            "--$mode"
    done
done

echo "========== MEMORY LEAK CHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    native/build/test_gemm \
    --quick

echo "========== RUNTIME DEPENDENCIES =========="

DEPS="$(ldd native/build/test_gemm)"

printf '%s\n' "$DEPS"

if grep -Ei 'lib(torch|c10|python)' <<<"$DEPS"; then
    echo "Unexpected PyTorch dependency"
    exit 1
fi

echo "========== LEGACY GEMM COMPARISON =========="

source minillm-cuda/.venv/bin/activate

export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=4
export PYTHONPATH="$ROOT/minillm-cuda:${PYTHONPATH:-}"

python - "$FIXTURES" <<'PY'
import sys
from pathlib import Path

import torch

from minillm.extension import (
    gemm_final,
    gemm_final_config,
    gemm_configs
)

root = Path(sys.argv[1])

# 获取原版配置的 BK
configs = {
    int(row[0]): int(row[3])
    for row in gemm_configs()
}

def make_input(count, period, bias, divisor):
    pattern = (
        torch.arange(
            period,
            dtype=torch.float32,
            device="cuda"
        ) - bias
    ) / divisor

    return (
        pattern.half()
        .repeat((count + period - 1) // period)
        [:count]
    )

passed = 0

for line in (root / "manifest.txt").read_text().splitlines():
    m, n, k, workspace, name = line.split()

    m, n, k, workspace = map(
        int, (m, n, k, workspace)
    )

    X = make_input(
        m * k, 17, 8, 8
    ).reshape(m, k)

    W = make_input(
        n * k, 31, 15, 16
    ).reshape(n, k)

    # 检查原版分派对应的 Workspace 大小
    config_id, requested_splits = gemm_final_config(
        m, n, k
    )

    if m == 0 or n == 0 or k == 0:
        expected_workspace = 0
    else:
        bk = configs[config_id]

        total_phases = (k + bk - 1) // bk

        splits = min(
            requested_splits,
            total_phases
        )

        expected_workspace = (
            splits * m * n * 4
            if splits > 1 else 0
        )

    assert workspace == expected_workspace, (
        name, workspace, expected_workspace
    )

    expected = gemm_final(X, W)

    if m * n == 0:
        actual = torch.empty(
            (m, n),
            dtype=torch.float16,
            device="cuda"
        )

        assert (root / f"{name}.bin").stat().st_size == 0
    else:
        actual = torch.from_file(
            str(root / f"{name}.bin"),
            shared=False,
            size=m * n,
            dtype=torch.float16
        ).reshape(m, n).cuda()

    torch.testing.assert_close(
        actual,
        expected,
        atol=0,
        rtol=0
    )

    error = (
        (actual.float() - expected.float())
        .abs().max().item()
        if m * n > 0 else 0.0
    )

    print(
        f"[PASS] {name}, "
        f"config={config_id}, "
        f"workspace={workspace}, "
        f"max_error={error:.8f}"
    )

    passed += 1

assert passed == 44

print(f"[PASS] Legacy comparison: {passed} cases")
PY

echo "========== ALL NATIVE GEMM CHECKS PASSED =========="
