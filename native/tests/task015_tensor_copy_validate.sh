#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "========== FULL REGRESSION =========="

bash native/tests/task015_tensor_validate.sh

echo "========== TENSOR COPY TEST =========="

ctest \
    --test-dir native/build \
    -R '^tensor_copy_test$' \
    --output-on-failure \
    -V

echo "========== TENSOR COPY MEMCHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    native/build/test_tensor_copy

echo "========== ALL TENSOR COPY CHECKS PASSED =========="
