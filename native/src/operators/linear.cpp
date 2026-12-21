#include "operator_utils.h"

namespace minillm::ops {

// 查询 Linear 所需的临时显存
std::size_t linearWorkspaceBytes(
    int64_t M,
    int64_t N,
    int64_t K)
{
    detail::require(
        M > 0 && N > 0 && K > 0,
        "Invalid Linear dimensions");

    // 单 Token 使用 GEMV，不需要 Workspace
    if (M == 1) {
        return 0;
    }

    return gemmWorkspaceBytes(M, N, K);
}

// 统一线性投影接口
void linear(
    Tensor& X,
    const Tensor& W,
    const Tensor* bias,
    Tensor& Y,
    Buffer& workspace,
    const CudaContext& context)
{
    // 检查输入和输出
    detail::checkTensor(X, context);
    detail::checkTensor(W, context);
    detail::checkTensor(Y, context);

    detail::require(
        X.dtype() == DType::FP16 &&
        W.dtype() == DType::FP16 &&
        Y.dtype() == DType::FP16,
        "Linear requires FP16 tensors");

    detail::require(
        X.ndim() == 3 &&
        W.ndim() == 2 &&
        Y.ndim() == 3,
        "Invalid Linear dimensions");

    const int64_t B = X.shape()[0];
    const int64_t S = X.shape()[1];
    const int64_t K = X.shape()[2];
    const int64_t N = W.shape()[0];

    detail::require(
        B > 0 && S > 0 && K > 0 && N > 0,
        "Invalid Linear shape");

    const int64_t M = B * S;

    detail::require(
        W.shape()[1] == K &&
        Y.shape()[0] == B &&
        Y.shape()[1] == S &&
        Y.shape()[2] == N,
        "Linear shape mismatch");

    detail::require(
        Y.data() != X.data() &&
        Y.data() != W.data(),
        "Linear output alias is not supported");

    // 检查可选 Bias
    if (bias != nullptr) {
        detail::checkTensor(*bias, context);

        detail::require(
            bias->dtype() == DType::FP16 &&
            bias->ndim() == 1 &&
            bias->shape()[0] == N &&
            bias->data() != Y.data(),
            "Invalid Linear bias");
    }

    // 检查工作空间
    const auto requiredBytes =
        linearWorkspaceBytes(M, N, K);

    if (requiredBytes > 0) {
        detail::require(
            workspace.device() == context.device() &&
            workspace.data() != nullptr &&
            workspace.bytes() >= requiredBytes,
            "Insufficient Linear workspace");
    }

    // 保存原始 Shape
    const auto inputShape = X.shape();
    const auto outputShape = Y.shape();

    try {
        if (M == 1) {
            // 单 Token：使用 GEMV
            X.reshape({K});
            Y.reshape({N});

            gemv(W, X, Y, context);
        }
        else {
            // 多 Token：使用 GEMM
            X.reshape({M, K});
            Y.reshape({M, N});

            gemm(X, W, Y, workspace, context);
        }
    }
    catch (...) {
        // 普通执行异常时恢复原始 Shape
        X.reshape(inputShape);
        Y.reshape(outputShape);
        throw;
    }

    // 恢复原始 Shape
    X.reshape(inputShape);
    Y.reshape(outputShape);

    // 可选 Bias，直接在 Y 中原地计算
    if (bias != nullptr) {
        biasAdd(Y, *bias, Y, context);
    }
}

} // namespace minillm::ops
