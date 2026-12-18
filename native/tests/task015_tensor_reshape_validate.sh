#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "========== FULL REGRESSION =========="

bash native/tests/task015_tensor_copy_validate.sh

echo "========== TENSOR RESHAPE TEST =========="

ctest \
    --test-dir native/build \
    -R '^tensor_reshape_test$' \
    --output-on-failure \
    -V

echo "========== TENSOR RESHAPE MEMCHECK =========="

compute-sanitizer \
    --tool memcheck \
    --leak-check full \
    --error-exitcode 1 \
    native/build/test_tensor_reshape

echo "========== ALL TENSOR RESHAPE CHECKS PASSED =========="
