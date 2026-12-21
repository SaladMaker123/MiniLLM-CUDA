#include "minillm/operators.h"

#include <cuda_fp16.h>

#include <cmath>
#include <limits>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace minillm;

void check(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// ============================================================
// Last Token 测试
// ============================================================

void testLastToken(
    int64_t B,
    int64_t S,
    int64_t H,
    const CudaContext& context)
{
    Tensor cpu(
        {B, S, H},
        DType::FP16,
        Device::cpu());

    auto* ptr =
        static_cast<uint16_t*>(cpu.data());

    for (std::size_t i = 0; i < cpu.numel(); ++i) {
        ptr[i] = static_cast<uint16_t>(i * 37 + 19);
    }

    Tensor input = cpu.to(context.device());

    Tensor output(
        {B, 1, H},
        DType::FP16,
        context.device());

    ops::lastToken(
        input, output, context);

    context.synchronize();

    Tensor result = output.to(Device::cpu());

    const auto* actual =
        static_cast<const uint16_t*>(result.data());

    for (int64_t b = 0; b < B; ++b) {
        check(
            std::memcmp(
                actual + b * H,
                ptr + (b * S + S - 1) * H,
                H * sizeof(uint16_t)) == 0,
            "Last Token data mismatch");
    }

    std::cout
        << "[PASS] Last Token"
        << " B=" << B
        << " S=" << S
        << " H=" << H << '\n';
}

// ============================================================
// Argmax 测试
// ============================================================

void testArgmax(
    int64_t B,
    int64_t V,
    int mode,
    bool rank2,
    const CudaContext& context)
{
    const std::vector<int64_t> shape =
        rank2
        ? std::vector<int64_t>{B, V}
        : std::vector<int64_t>{B, 1, V};

    Tensor cpu(
        shape, DType::FP16, Device::cpu());

    auto* ptr =
        static_cast<__half*>(cpu.data());

    const float inf =
        std::numeric_limits<float>::infinity();

    const float nan =
        std::numeric_limits<float>::quiet_NaN();

    for (int64_t b = 0; b < B; ++b) {
        auto* row = ptr + b * V;

        for (int64_t i = 0; i < V; ++i) {
            const float value =
                static_cast<float>(
                    (i * 19 + b * 13) % 107 - 106
                ) / 64.0f;

            row[i] = __float2half_rn(value);
        }

        const int64_t a =
            (V / 3 + b * 13) % V;

        const int64_t last = V - 1;

        if (mode == 0) {
            // 最大值位于不同的位置
            const int64_t pos =
                b % 2 == 0 ? a : last;

            row[pos] = __float2half_rn(5.0f);
        }
        else if (mode == 1) {
            // 相同最大值，应该选择最小下标
            row[a] = __float2half_rn(5.0f);
            row[last] = __float2half_rn(5.0f);
        }
        else if (mode == 2) {
            // 全部为负无穷
            for (int64_t i = 0; i < V; ++i) {
                row[i] = __float2half_rn(-inf);
            }
        }
        else if (mode == 3) {
            // 出现相同的正无穷
            row[a] = __float2half_rn(inf);
            row[last] = __float2half_rn(inf);
        }
        else if (mode == 4) {
            // 确定性 NaN 策略
            row[a] = __float2half_rn(nan);
            row[last] = __float2half_rn(nan);
        }
    }

    // CPU 参考结果
    std::vector<int64_t> expected(B);

    for (int64_t b = 0; b < B; ++b) {
        const auto* row = ptr + b * V;

        int64_t bestIndex = 0;
        float bestValue = __half2float(row[0]);

        for (int64_t i = 1; i < V; ++i) {
            const float value =
                __half2float(row[i]);

            if (!std::isnan(bestValue) &&
                (std::isnan(value) ||
                 value > bestValue)) {
                bestValue = value;
                bestIndex = i;
            }
        }

        expected[b] = bestIndex;
    }

    Tensor logits =
        cpu.to(context.device());

    Tensor ids(
        {B, 1},
        DType::INT64,
        context.device());

    const std::size_t bytes =
        ops::argmaxWorkspaceBytes(B, V);

    Buffer workspace(bytes, context.device());

    ops::argmax(
        logits, ids, workspace, context);

    context.synchronize();

    Tensor idsCpu =
        ids.to(Device::cpu());

    const auto* actual =
        static_cast<const int64_t*>(idsCpu.data());

    for (int64_t b = 0; b < B; ++b) {
        check(
            actual[b] == expected[b],
            "Argmax result mismatch");
    }

    std::cout
        << "[PASS] Argmax"
        << " B=" << B
        << " V=" << V
        << " mode=" << mode
        << " workspace=" << bytes
        << '\n';
}

// ============================================================
// Last Token -> Argmax -> Embedding 联合测试
// ============================================================

void testPipeline(const CudaContext& context)
{
    constexpr int64_t B = 2;
    constexpr int64_t S = 3;
    constexpr int64_t V = 17;
    constexpr int64_t H = 4;

    Tensor logitsCpu(
        {B, S, V},
        DType::FP16,
        Device::cpu());

    Tensor weightsCpu(
        {V, H},
        DType::FP16,
        Device::cpu());

    auto* logits =
        static_cast<__half*>(logitsCpu.data());

    auto* weights =
        static_cast<__half*>(weightsCpu.data());

    for (std::size_t i = 0; i < logitsCpu.numel(); ++i) {
        logits[i] = __float2half_rn(-1.0f);
    }

    // 两个 Batch 的最后一个 Token 分别选择 ID 2 和 4
    logits[(0 * S + S - 1) * V + 2] =
        __float2half_rn(10.0f);

    logits[(1 * S + S - 1) * V + 4] =
        __float2half_rn(10.0f);

    for (std::size_t i = 0;
         i < weightsCpu.numel();
         ++i) {
        weights[i] =
            __float2half_rn(static_cast<float>(i));
    }

    Tensor input =
        logitsCpu.to(context.device());

    Tensor weightGpu =
        weightsCpu.to(context.device());

    Tensor last(
        {B, 1, V},
        DType::FP16,
        context.device());

    Tensor ids(
        {B, 1},
        DType::INT64,
        context.device());

    Tensor output(
        {B, 1, H},
        DType::FP16,
        context.device());

    Buffer workspace(
        ops::argmaxWorkspaceBytes(B, V),
        context.device());

    // 所有操作在同一 Stream 中连续执行
    ops::lastToken(input, last, context);

    ops::argmax(last, ids, workspace, context);

    ops::embedding(
        ids, weightGpu, output, context);

    context.synchronize();

    Tensor result =
        output.to(Device::cpu());

    const auto* actual =
        static_cast<const __half*>(result.data());

    check(
        std::memcmp(
            actual,
            weights + 2 * H,
            H * sizeof(__half)) == 0,
        "Pipeline Batch 0 mismatch");

    check(
        std::memcmp(
            actual + H,
            weights + 4 * H,
            H * sizeof(__half)) == 0,
        "Pipeline Batch 1 mismatch");

    std::cout
        << "[PASS] Last Token + Argmax + Embedding pipeline\n";
}

// ============================================================
// 非法输入测试
// ============================================================

template<typename F>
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
    const Device gpu = context.device();

    Tensor emptySeq(
        {1, 0, 8}, DType::FP16, gpu);

    Tensor input(
        {1, 3, 8}, DType::FP16, gpu);

    Tensor output(
        {1, 1, 8}, DType::FP16, gpu);

    Tensor wrongOutput(
        {1, 1, 7}, DType::FP16, gpu);

    expectInvalid([&]() {
        ops::lastToken(
            emptySeq, output, context);
    }, "Reject empty sequence");

    expectInvalid([&]() {
        ops::lastToken(
            input, wrongOutput, context);
    }, "Reject Last Token output shape");

    Tensor logits(
        {1, 1, 8193}, DType::FP16, gpu);

    Tensor wrongLogits(
        {1, 2, 8193}, DType::FP16, gpu);

    Tensor ids(
        {1, 1}, DType::INT64, gpu);

    Tensor wrongIds(
        {1, 1}, DType::INT32, gpu);

    Buffer workspace(
        ops::argmaxWorkspaceBytes(1, 8193),
        gpu);

    Buffer insufficient(1, gpu);

    expectInvalid([&]() {
        ops::argmax(
            logits, wrongIds, workspace, context);
    }, "Reject invalid Argmax output dtype");

    expectInvalid([&]() {
        ops::argmax(
            logits, ids, insufficient, context);
    }, "Reject insufficient Argmax workspace");

    expectInvalid([&]() {
        ops::argmax(
            wrongLogits, ids, workspace, context);
    }, "Reject multiple logit rows per batch");
}

int main(int argc, char** argv)
{
    try {
        const bool full =
            argc > 1 &&
            std::string(argv[1]) == "--full";

        CudaContext context(Device::cuda());

        // 快速测试
        testLastToken(1, 3, 7, context);
        testLastToken(2, 5, 33, context);

        testArgmax(1, 17, 0, false, context);
        testArgmax(2, 4097, 1, true, context);
        testArgmax(1, 151936, 0, false, context);

        testPipeline(context);
        testInvalid(context);

        if (full) {
            // Qwen2.5 典型形状
            testLastToken(1, 256, 896, context);
            testLastToken(2, 37, 896, context);
            testLastToken(4, 1, 896, context);
            testLastToken(0, 37, 896, context);

            // Tile 边界
            testArgmax(1, 1, 0, true, context);
            testArgmax(2, 257, 1, false, context);
            testArgmax(2, 4095, 0, false, context);
            testArgmax(2, 4096, 0, false, context);
            testArgmax(2, 4097, 0, false, context);
            testArgmax(4, 8193, 1, false, context);

            // 无穷大与 NaN
            testArgmax(2, 8193, 2, false, context);
            testArgmax(2, 8193, 3, false, context);
            testArgmax(2, 8193, 4, false, context);

            // 实际词表大小
            testArgmax(1, 151936, 1, false, context);
            testArgmax(2, 151936, 0, false, context);
            testArgmax(4, 151936, 0, false, context);

            // 空 Batch
            testArgmax(0, 151936, 0, false, context);
        }

        std::cout
            << "[PASS] All generation operator tests passed\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] "
                  << e.what() << '\n';

        return 1;
    }
}
