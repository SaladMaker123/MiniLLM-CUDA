#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "========== NATIVE REGRESSION =========="

bash native/tests/task015_tensor_reshape_validate.sh

echo "========== CUDA CONTEXT TEST =========="

ctest \
    --test-dir native/build \
    -R '^cuda_context_test$' \
    --output-on-failure \
    -V

echo "========== CONTEXT MEMCHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    native/build/test_cuda_context

echo "========== CONTEXT RACECHECK =========="

compute-sanitizer \
    --tool racecheck \
    --error-exitcode 1 \
    native/build/test_cuda_context

echo "========== CONTEXT SYNCCHECK =========="

compute-sanitizer \
    --tool synccheck \
    --error-exitcode 1 \
    native/build/test_cuda_context

echo "========== RUNTIME DEPENDENCIES =========="

DEPS="$(ldd native/build/test_cuda_context)"

printf '%s\n' "$DEPS"

if grep -Ei 'lib(torch|c10|python)' <<<"$DEPS"; then
    echo "Unexpected PyTorch or Python dependency"
    exit 1
fi

echo "========== ALL CUDA CONTEXT CHECKS PASSED =========="
