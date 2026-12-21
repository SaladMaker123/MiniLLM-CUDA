#include "minillm/operators.h"

#include <cuda_fp16.h>

#include <cstring>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace minillm;

void check(bool condition, const std::string& name)
{
    if (!condition) {
        throw std::runtime_error(name);
    }
}

void fillTensor(Tensor& tensor, int seed)
{
    auto* ptr = static_cast<__half*>(tensor.data());

    for (std::size_t i = 0; i < tensor.numel(); ++i) {
        const int value =
            static_cast<int>((i * 13 + seed) % 97) - 48;

        ptr[i] = __float2half_rn(value * 0.0625f);
    }
}

__half referenceAdd(__half a, __half b)
{
    return __float2half_rn(
        __half2float(a) + __half2float(b));
}

void compare(
    const Tensor& actual,
    const std::vector<__half>& expected,
    const CudaContext& context,
    const std::string& name)
{
    context.synchronize();

    Tensor cpu = actual.to(Device::cpu());

    check(cpu.numel() == expected.size(),
          name + ": incorrect element count");

    if (cpu.nbytes() != 0) {
        check(
            std::memcmp(
                cpu.data(),
                expected.data(),
                cpu.nbytes()) == 0,
            name + ": data mismatch");
    }

    std::cout << "[PASS] " << name << '\n';
}

// ============================================================
// Embedding 测试
// ============================================================

void testEmbedding(
    int64_t B,
    int64_t S,
    int64_t V,
    int64_t H,
    bool invalidIds,
    const CudaContext& context)
{
    Tensor idsCpu(
        {B, S}, DType::INT64, Device::cpu());

    Tensor weightsCpu(
        {V, H}, DType::FP16, Device::cpu());

    fillTensor(weightsCpu, 7);

    auto* ids = static_cast<int64_t*>(idsCpu.data());

    for (std::size_t i = 0; i < idsCpu.numel(); ++i) {
        ids[i] = static_cast<int64_t>(i * 17) % V;
    }

    if (invalidIds && idsCpu.numel() >= 2) {
        ids[0] = -1;
        ids[1] = V;
    }

    const auto* weights =
        static_cast<const __half*>(weightsCpu.data());

    std::vector<__half> expected(
        idsCpu.numel() * H);

    for (std::size_t i = 0; i < idsCpu.numel(); ++i) {
        for (int64_t j = 0; j < H; ++j) {
            if (ids[i] >= 0 && ids[i] < V) {
                expected[i * H + j] =
                    weights[ids[i] * H + j];
            }
            else {
                expected[i * H + j] =
                    __float2half_rn(0.0f);
            }
        }
    }

    Tensor idsGpu = idsCpu.to(context.device());
    Tensor weightsGpu = weightsCpu.to(context.device());

    Tensor output(
        {B, S, H},
        DType::FP16,
        context.device());

    ops::embedding(
        idsGpu, weightsGpu, output, context);

    compare(
        output, expected, context,
        "Embedding B=" + std::to_string(B) +
        " S=" + std::to_string(S) +
        " H=" + std::to_string(H) +
        (invalidIds ? " invalid IDs" : ""));
}

// ============================================================
// Residual Add 测试
// ============================================================

void testResidual(
    const std::vector<int64_t>& shape,
    const CudaContext& context)
{
    Tensor xCpu(shape, DType::FP16, Device::cpu());
    Tensor rCpu(shape, DType::FP16, Device::cpu());

    fillTensor(xCpu, 3);
    fillTensor(rCpu, 19);

    const auto* x =
        static_cast<const __half*>(xCpu.data());

    const auto* r =
        static_cast<const __half*>(rCpu.data());

    std::vector<__half> expected(xCpu.numel());

    for (std::size_t i = 0; i < expected.size(); ++i) {
        expected[i] = referenceAdd(x[i], r[i]);
    }

    Tensor xGpu = xCpu.to(context.device());
    Tensor rGpu = rCpu.to(context.device());

    Tensor output(
        shape, DType::FP16, context.device());

    // 非原地计算
    ops::residualAdd(
        xGpu, rGpu, output, context);

    compare(
        output, expected, context,
        "Residual Add elements=" +
        std::to_string(expected.size()));

    // 原地计算
    ops::residualAdd(
        xGpu, rGpu, xGpu, context);

    compare(
        xGpu, expected, context,
        "Residual Add in-place");
}

// ============================================================
// Bias Add 测试
// ============================================================

void testBias(
    const std::vector<int64_t>& shape,
    const CudaContext& context)
{
    const int64_t H = shape.back();

    Tensor xCpu(shape, DType::FP16, Device::cpu());
    Tensor bCpu({H}, DType::FP16, Device::cpu());

    fillTensor(xCpu, 5);
    fillTensor(bCpu, 23);

    const auto* x =
        static_cast<const __half*>(xCpu.data());

    const auto* bias =
        static_cast<const __half*>(bCpu.data());

    std::vector<__half> expected(xCpu.numel());

    for (std::size_t i = 0; i < expected.size(); ++i) {
        expected[i] = referenceAdd(
            x[i], bias[i % H]);
    }

    Tensor xGpu = xCpu.to(context.device());
    Tensor bGpu = bCpu.to(context.device());

    Tensor output(
        shape, DType::FP16, context.device());

    ops::biasAdd(
        xGpu, bGpu, output, context);

    compare(
        output, expected, context,
        "Bias Add elements=" +
        std::to_string(expected.size()));

    // 原地计算
    ops::biasAdd(
        xGpu, bGpu, xGpu, context);

    compare(
        xGpu, expected, context,
        "Bias Add in-place");
}

// ============================================================
// 同一 Stream 连续执行多个算子
// ============================================================

void testPipeline(const CudaContext& context)
{
    constexpr int64_t B = 2;
    constexpr int64_t S = 3;
    constexpr int64_t V = 11;
    constexpr int64_t H = 7;

    Tensor idsCpu(
        {B, S}, DType::INT64, Device::cpu());

    Tensor wCpu(
        {V, H}, DType::FP16, Device::cpu());

    Tensor bCpu(
        {H}, DType::FP16, Device::cpu());

    Tensor rCpu(
        {B, S, H}, DType::FP16, Device::cpu());

    auto* ids = static_cast<int64_t*>(idsCpu.data());

    for (int64_t i = 0; i < B * S; ++i) {
        ids[i] = i + 1;
    }

    fillTensor(wCpu, 3);
    fillTensor(bCpu, 17);
    fillTensor(rCpu, 29);

    const auto* w =
        static_cast<const __half*>(wCpu.data());

    const auto* b =
        static_cast<const __half*>(bCpu.data());

    const auto* r =
        static_cast<const __half*>(rCpu.data());

    std::vector<__half> expected(B * S * H);

    for (int64_t i = 0; i < B * S; ++i) {
        for (int64_t j = 0; j < H; ++j) {
            const auto first =
                referenceAdd(w[ids[i] * H + j], b[j]);

            expected[i * H + j] =
                referenceAdd(first, r[i * H + j]);
        }
    }

    Tensor idsGpu = idsCpu.to(context.device());
    Tensor wGpu = wCpu.to(context.device());
    Tensor bGpu = bCpu.to(context.device());
    Tensor rGpu = rCpu.to(context.device());

    Tensor output(
        {B, S, H}, DType::FP16, context.device());

    // 算子之间没有进行额外同步
    ops::embedding(
        idsGpu, wGpu, output, context);

    ops::biasAdd(
        output, bGpu, output, context);

    ops::residualAdd(
        output, rGpu, output, context);

    compare(
        output, expected, context,
        "Embedding + Bias + Residual pipeline");
}

// ============================================================
// 非法输入测试
// ============================================================

template <typename F>
void expectInvalid(F function, const char* name)
{
    try {
        function();
    }
    catch (const std::invalid_argument&) {
        std::cout << "[PASS] " << name << '\n';
        return;
    }

    throw std::runtime_error(
        std::string("Invalid input accepted: ") + name);
}

void testInvalid(const CudaContext& context)
{
    Device gpu = context.device();

    Tensor x({2, 8}, DType::FP16, gpu);
    Tensor y({2, 8}, DType::FP16, gpu);
    Tensor wrongShape({2, 7}, DType::FP16, gpu);
    Tensor wrongDtype({2, 8}, DType::FP32, gpu);

    Tensor bias({7}, DType::FP16, gpu);

    Tensor ids({1, 2}, DType::INT32, gpu);
    Tensor weights({10, 8}, DType::FP16, gpu);
    Tensor output({1, 2, 8}, DType::FP16, gpu);

    Tensor cpu({2, 8}, DType::FP16, Device::cpu());

    expectInvalid([&]() {
        ops::residualAdd(
            x, wrongShape, y, context);
    }, "Reject residual shape mismatch");

    expectInvalid([&]() {
        ops::residualAdd(
            x, wrongDtype, y, context);
    }, "Reject residual dtype mismatch");

    expectInvalid([&]() {
        ops::residualAdd(
            x, cpu, y, context);
    }, "Reject CPU input");

    expectInvalid([&]() {
        ops::biasAdd(
            x, bias, y, context);
    }, "Reject invalid bias shape");

    expectInvalid([&]() {
        ops::embedding(
            ids, weights, output, context);
    }, "Reject invalid Token ID dtype");

    Tensor validIds({1, 2}, DType::INT64, gpu);

    expectInvalid([&]() {
        ops::embedding(
            validIds, weights, y, context);
    }, "Reject invalid embedding output shape");
}

int main(int argc, char** argv)
{
    try {
        const bool full =
            argc > 1 &&
            std::string(argv[1]) == "--full";

        CudaContext context(Device::cuda());

        // 快速测试
        testEmbedding(1, 1, 17, 1, false, context);
        testEmbedding(2, 5, 17, 33, true, context);

        testResidual({1}, context);
        testResidual({257}, context);

        testBias({3, 17}, context);

        testPipeline(context);
        testInvalid(context);

        if (full) {
            // 模型实际使用的典型维度
            testEmbedding(
                1, 256, 257, 896, false, context);

            testEmbedding(
                2, 37, 257, 896, false, context);

            testEmbedding(
                4, 1, 257, 896, false, context);

            testEmbedding(
                2, 0, 257, 896, false, context);

            testResidual({1, 256, 896}, context);
            testResidual({2, 37, 896}, context);
            testResidual({4, 1, 896}, context);
            testResidual({0, 896}, context);
            testResidual({1025}, context);

            testBias({512, 896}, context);
            testBias({512, 128}, context);
            testBias({2, 37, 896}, context);
            testBias({2, 3, 4864}, context);
            testBias({0, 896}, context);
            testBias({2, 0}, context);
            testBias({4, 1}, context);
        }

        context.synchronize();

        std::cout
            << "[PASS] All basic operator tests passed\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
