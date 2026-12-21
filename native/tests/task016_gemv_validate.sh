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

echo "========== NATIVE GEMV TEST =========="

FIXTURES="$(mktemp -d /tmp/minillm_gemv.XXXXXX)"

trap 'rm -rf "$FIXTURES"' EXIT

native/build/test_gemv --dump "$FIXTURES"

echo "========== COMPUTE SANITIZER =========="

for tool in memcheck racecheck synccheck
do
    for mode in quick special
    do
        echo "========== $tool / $mode =========="

        compute-sanitizer \
            --tool "$tool" \
            --error-exitcode 1 \
            native/build/test_gemv \
            "--$mode"
    done
done

echo "========== MEMORY LEAK CHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    native/build/test_gemv \
    --quick

echo "========== RUNTIME DEPENDENCIES =========="

DEPS="$(ldd native/build/test_gemv)"

printf '%s\n' "$DEPS"

if grep -Ei 'lib(torch|c10|python)' <<<"$DEPS"; then
    echo "Unexpected PyTorch dependency"
    exit 1
fi

echo "========== LEGACY GEMV COMPARISON =========="

source minillm-cuda/.venv/bin/activate

export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=4
export PYTHONPATH="$ROOT/minillm-cuda:${PYTHONPATH:-}"

python - "$FIXTURES" <<'PY'
import sys
from pathlib import Path

import torch

from minillm.extension import gemv_final

root = Path(sys.argv[1])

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
    n, k, name = line.split()

    n, k = int(n), int(k)

    W = make_input(
        n * k, 31, 15, 16
    ).reshape(n, k)

    X = make_input(k, 17, 8, 8)

    expected = gemv_final(W, X)

    if n == 0:
        actual = torch.empty(
            (0,),
            dtype=torch.float16,
            device="cuda"
        )

        assert (root / f"{name}.bin").stat().st_size == 0
    else:
        actual = torch.from_file(
            str(root / f"{name}.bin"),
            shared=False,
            size=n,
            dtype=torch.float16
        ).cuda()

    torch.testing.assert_close(
        actual,
        expected,
        atol=0,
        rtol=0
    )

    error = (
        (actual.float() - expected.float())
        .abs().max().item()
        if n > 0 else 0.0
    )

    print(
        f"[PASS] {name}, "
        f"max_error={error:.8f}"
    )

    passed += 1

assert passed == 21

print(f"[PASS] Legacy comparison: {passed} cases")
PY

echo "========== ALL NATIVE GEMV CHECKS PASSED =========="
