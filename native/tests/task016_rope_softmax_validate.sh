#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

ROOT="$PWD"

echo "========== NATIVE REGRESSION =========="

bash native/tests/task016_norm_activation_validate.sh

echo "========== ROPE SOFTMAX TEST =========="

ctest \
    --test-dir native/build \
    -R '^rope_softmax_test$' \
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
            native/build/test_rope_softmax \
            "--$mode"
    done
done

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    native/build/test_rope_softmax \
    --quick

echo "========== RUNTIME DEPENDENCIES =========="

DEPS="$(ldd native/build/test_rope_softmax)"

printf '%s\n' "$DEPS"

if grep -Ei 'lib(torch|c10|python)' <<<"$DEPS"; then
    echo "Unexpected PyTorch dependency"
    exit 1
fi

echo "========== LEGACY NUMERICAL COMPARISON =========="

FIXTURES="$(mktemp -d /tmp/minillm_rope_softmax.XXXXXX)"

trap 'rm -rf "$FIXTURES"' EXIT

native/build/test_rope_softmax \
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
import math
from pathlib import Path

import torch

from minillm.extension import rope_final, softmax_final

root = Path(sys.argv[1])

passed = 0

for line in (root / "manifest.txt").read_text().splitlines():

    op, type_name, a, b, c, d, name = line.split()

    a, b, c, d = map(int, (a, b, c, d))

    dtype = (
        torch.float16
        if type_name == "fp16"
        else torch.float32
    )

    def read(suffix, shape):
        return torch.from_file(
            str(root / f"{name}_{suffix}.bin"),
            shared=False,
            size=math.prod(shape),
            dtype=dtype
        ).reshape(shape).cuda()

    if op == "rope":
        Q = read("q", (a, b, d))
        K = read("k", (a, c, d))
        Cos = read("c", (a, d // 2))
        Sin = read("s", (a, d // 2))

        qref, kref = rope_final(Q, K, Cos, Sin)

        qo = read("qo", (a, b, d))
        ko = read("ko", (a, c, d))

        pairs = [(qo, qref), (ko, kref)]

        atol = 1e-3
        rtol = 1e-3

    else:
        X = read("x", (a, b))
        actual = read("y", (a, b))

        expected = softmax_final(X)

        pairs = [(actual, expected)]

        atol = 1e-5
        rtol = 1e-3

    max_error = 0.0

    for actual, expected in pairs:
        torch.testing.assert_close(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
            equal_nan=True
        )

        valid = (
            torch.isfinite(actual) &
            torch.isfinite(expected)
        )

        if valid.any().item():
            error = (
                actual[valid].float() -
                expected[valid].float()
            ).abs().max().item()

            max_error = max(max_error, error)

    passed += 1

    print(
        f"[PASS] {name}, max_error={max_error:.8f}"
    )

assert passed > 0

print(f"[PASS] Legacy comparison: {passed} cases")
PY

echo "========== ALL NATIVE ROPE SOFTMAX CHECKS PASSED =========="
