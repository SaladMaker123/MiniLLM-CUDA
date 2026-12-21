#include "minillm/operators.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace minillm;

namespace {

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// 生成可重复的 FP16 测试数据
void fillTensor(Tensor& tensor, uint32_t seed)
{
    auto* ptr = static_cast<__half*>(tensor.data());

    for (std::size_t i = 0; i < tensor.numel(); ++i) {
        seed = seed * 1664525u + 1013904223u;

        const int value =
            static_cast<int>((seed >> 16) % 17) - 8;

        ptr[i] = __float2half_rn(
            static_cast<float>(value) / 32.0f);
    }
}

void runCase(
    int64_t B,
    int64_t S,
    int64_t N,
    int64_t K,
    bool useBias,
    const CudaContext& context)
{
    const int64_t M = B * S;
    const auto device = context.device();

    // 创建 CPU 测试数据
    Tensor hX({B, S, K}, DType::FP16);
    Tensor hW({N, K}, DType::FP16);
    Tensor hBias({N}, DType::FP16);

    fillTensor(hX, 123);
    fillTensor(hW, 456);
    fillTensor(hBias, 789);

    // 迁移到 GPU
    Tensor X = hX.to(device);
    Tensor W = hW.to(device);
    Tensor bias = hBias.to(device);

    Tensor Y({B, S, N}, DType::FP16, device);

    const auto bytes =
        ops::linearWorkspaceBytes(M, N, K);

    Buffer workspace(bytes, device);

    const auto xShape = X.shape();
    const auto yShape = Y.shape();

    const void* xAddress = X.data();
    const void* yAddress = Y.data();

    // 执行统一 Linear 接口
    ops::linear(
        X,
        W,
        useBias ? &bias : nullptr,
        Y,
        workspace,
        context);

    // 检查 Shape 和底层地址没有变化
    require(X.shape() == xShape,
            "Input shape changed");

    require(Y.shape() == yShape,
            "Output shape changed");

    require(X.data() == xAddress,
            "Input address changed");

    require(Y.data() == yAddress,
            "Output address changed");

    // 直接调用原生 GEMV / GEMM 作为对照
    Tensor reference(
        {B, S, N}, DType::FP16, device);

    if (M == 1) {
        X.reshape({K});
        reference.reshape({N});

        ops::gemv(W, X, reference, context);
    }
    else {
        X.reshape({M, K});
        reference.reshape({M, N});

        ops::gemm(
            X, W, reference,
            workspace, context);
    }

    X.reshape({B, S, K});
    reference.reshape({B, S, N});

    if (useBias) {
        ops::biasAdd(
            reference, bias,
            reference, context);
    }

    context.synchronize();

    Tensor hY = Y.to(Device::cpu());

    Tensor hReference =
        reference.to(Device::cpu());

    // 与直接调用原生算子进行逐字节比较
    require(
        std::memcmp(
            hY.data(),
            hReference.data(),
            hY.nbytes()) == 0,
        "Linear differs from native operators");

    // 独立 CPU FP32 参考计算
    const auto* xPtr =
        static_cast<const __half*>(hX.data());

    const auto* wPtr =
        static_cast<const __half*>(hW.data());

    const auto* biasPtr =
        static_cast<const __half*>(hBias.data());

    const auto* yPtr =
        static_cast<const __half*>(hY.data());

    const auto samples =
        std::min<std::size_t>(257, hY.numel());

    float maxError = 0.0f;

    // 抽样检查矩阵乘法结果
    for (std::size_t i = 0; i < samples; ++i) {
        const auto index =
            i * (hY.numel() - 1) /
            std::max<std::size_t>(1, samples - 1);

        const int64_t row = index / N;
        const int64_t col = index % N;

        float sum = 0.0f;

        for (int64_t k = 0; k < K; ++k) {
            sum +=
                __half2float(xPtr[row * K + k]) *
                __half2float(wPtr[col * K + k]);
        }

        // GEMV / GEMM 首先转换为 FP16
        float expected =
            __half2float(__float2half_rn(sum));

        // Bias Add 后再次转换为 FP16
        if (useBias) {
            expected = __half2float(
                __float2half_rn(
                    expected +
                    __half2float(biasPtr[col])));
        }

        const float actual =
            __half2float(yPtr[index]);

        require(
            std::isfinite(actual),
            "Non-finite Linear result");

        maxError = std::max(
            maxError,
            std::fabs(actual - expected));
    }

    require(
        maxError <= 0.01f,
        "Linear CPU reference mismatch");

    // 检查原始输入的数据没有被修改
    Tensor hInput = X.to(Device::cpu());

    require(
        std::memcmp(
            hInput.data(),
            hX.data(),
            hX.nbytes()) == 0,
        "Linear modified input values");

    std::cout
        << "[PASS] Linear"
        << " B=" << B
        << " S=" << S
        << " N=" << N
        << " K=" << K
        << " bias=" << useBias
        << " workspace=" << bytes
        << " max_error=" << maxError
        << '\n';
}

template<typename F>
void expectReject(const char* name, F&& function)
{
    bool rejected = false;

    try {
        function();
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, name);

    std::cout << "[PASS] " << name << '\n';
}

void testInvalid(const CudaContext& context)
{
    const auto device = context.device();

    Tensor X({1, 37, 896}, DType::FP16, device);
    Tensor W({896, 896}, DType::FP16, device);
    Tensor Y({1, 37, 896}, DType::FP16, device);

    Tensor wrongBias(
        {128}, DType::FP16, device);

    Tensor wrongOutput(
        {1, 37, 128}, DType::FP16, device);

    Tensor wrongType(
        {1, 37, 896}, DType::FP32, device);

    Buffer workspace(
        ops::linearWorkspaceBytes(37, 896, 896),
        device);

    Buffer emptyWorkspace(0, device);

    expectReject("Reject invalid bias", [&] {
        ops::linear(
            X, W, &wrongBias,
            Y, workspace, context);
    });

    expectReject("Reject invalid output shape", [&] {
        ops::linear(
            X, W, nullptr,
            wrongOutput, workspace, context);
    });

    expectReject("Reject invalid dtype", [&] {
        ops::linear(
            wrongType, W, nullptr,
            Y, workspace, context);
    });

    expectReject("Reject aliased output", [&] {
        ops::linear(
            X, W, nullptr,
            X, workspace, context);
    });

    require(
        workspace.bytes() > 0,
        "Expected Split-K workspace");

    expectReject("Reject insufficient workspace", [&] {
        ops::linear(
            X, W, nullptr,
            Y, emptyWorkspace, context);
    });

    expectReject("Reject invalid dimensions", [&] {
        ops::linearWorkspaceBytes(0, 896, 896);
    });

    require(
        X.shape() ==
            std::vector<int64_t>{1, 37, 896},
        "Input shape changed after rejection");

    require(
        Y.shape() ==
            std::vector<int64_t>{1, 37, 896},
        "Output shape changed after rejection");

    std::cout << "[PASS] Invalid input tests\n";
}

} // namespace

int main(int argc, char** argv)
{
    try {
        CudaContext context(Device::cuda());

        const bool full =
            argc > 1 &&
            std::string(argv[1]) == "--full";

        // GEMV 路径
        runCase(1, 1, 17, 33, false, context);
        runCase(1, 1, 896, 896, true, context);

        // GEMM 路径
        runCase(2, 3, 17, 33, true, context);
        runCase(1, 37, 896, 896, true, context);

        testInvalid(context);

        if (full) {
            // Qwen2.5 Q / K / V / O Projection
            runCase(1, 256, 896, 896, true, context);
            runCase(1, 256, 128, 896, true, context);
            runCase(1, 37, 896, 896, false, context);

            // Gate / Up / Down Projection
            runCase(1, 37, 4864, 896, false, context);
            runCase(1, 37, 896, 4864, false, context);

            // Decode
            runCase(1, 1, 128, 896, true, context);
            runCase(1, 1, 4864, 896, false, context);
            runCase(1, 1, 896, 4864, false, context);

            // 多 Batch
            runCase(4, 1, 896, 896, true, context);
            runCase(4, 1, 896, 4864, false, context);
            runCase(2, 17, 128, 896, true, context);
        }

        std::cout
            << "[PASS] All Linear tests passed\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
