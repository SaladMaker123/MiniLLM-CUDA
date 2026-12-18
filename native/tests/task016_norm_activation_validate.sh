#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

ROOT="$PWD"

echo "========== NATIVE REGRESSION =========="

bash native/tests/task016_context_validate.sh

echo "========== NATIVE OPERATOR TEST =========="

ctest \
    --test-dir native/build \
    -R '^norm_activation_test$' \
    --output-on-failure \
    -V

echo "========== COMPUTE SANITIZER =========="

for tool in memcheck racecheck synccheck
do
    for mode in quick special
    do
        echo "========== $tool / $mode =========="

        compute-sanitizer \
            --tool "$tool" \
            --error-exitcode 1 \
            native/build/test_norm_activation \
            "--$mode"
    done
done

echo "========== OPERATOR MEMCHECK LEAK TEST =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    native/build/test_norm_activation \
    --quick

echo "========== RUNTIME DEPENDENCIES =========="

DEPS="$(ldd native/build/test_norm_activation)"

printf '%s\n' "$DEPS"

if grep -Ei 'lib(torch|c10|python)' <<<"$DEPS"; then
    echo "Unexpected PyTorch dependency"
    exit 1
fi

echo "========== LEGACY NUMERICAL COMPARISON =========="

FIXTURES="$(mktemp -d /tmp/minillm_norm.XXXXXX)"

trap 'rm -rf "$FIXTURES"' EXIT

native/build/test_norm_activation \
    --dump "$FIXTURES"

source minillm-cuda/.venv/bin/activate

export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=4
export PYTHONPATH="$ROOT/minillm-cuda:${PYTHONPATH:-}"

python - "$FIXTURES" <<'PY'
import sys
from pathlib import Path

import torch

from minillm.extension import rmsnorm, swiglu

root = Path(sys.argv[1])

passed = 0

for line in (root / "manifest.txt").read_text().splitlines():

    op, dtype_name, m, n, name = line.split()

    m = int(m)
    n = int(n)

    dtype = (
        torch.float16
        if dtype_name == "fp16"
        else torch.float32
    )

    def read(suffix, shape, count):
        return torch.from_file(
            str(root / f"{name}_{suffix}.bin"),
            shared=False,
            size=count,
            dtype=dtype
        ).reshape(shape).cuda()

    A = read("a", (m, n), m * n)

    if op == "rms":
        B = read("b", (n,), n)

        expected = rmsnorm(A, B, 1e-6)

    else:
        B = read("b", (m, n), m * n)

        expected = swiglu(A, B)

    actual = read("y", (m, n), m * n)

    torch.testing.assert_close(
        actual,
        expected,
        atol=2e-3 if dtype == torch.float16 else 2e-5,
        rtol=5e-3 if dtype == torch.float16 else 1e-4
    )

    error = (
        actual.float() - expected.float()
    ).abs().max().item()

    passed += 1

    print(
        f"[PASS] {name}, max_error={error:.8f}"
    )

assert passed > 0

print(f"[PASS] Legacy comparison: {passed} cases")
PY

echo "========== ALL NATIVE NORM ACTIVATION CHECKS PASSED =========="
