#include "minillm/rope_table.h"
#include "minillm/operators.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace minillm;

void check(bool condition, const std::string& name)
{
    if (!condition) {
        throw std::runtime_error(name);
    }
}

void testGather(
    const RopeTable& table,
    int64_t start,
    int64_t B,
    int64_t S,
    const CudaContext& context)
{
    const int64_t halfD = table.headDim() / 2;

    Tensor cos(
        {B * S, halfD},
        DType::FP16,
        context.device());

    Tensor sin(
        {B * S, halfD},
        DType::FP16,
        context.device());

    table.gather(
        start, B, S, cos, sin, context);

    context.synchronize();

    Tensor cosCpu = cos.to(Device::cpu());
    Tensor sinCpu = sin.to(Device::cpu());

    Tensor allCos =
        table.cosTable().to(Device::cpu());

    Tensor allSin =
        table.sinTable().to(Device::cpu());

    const auto* c =
        static_cast<const uint16_t*>(cosCpu.data());

    const auto* s =
        static_cast<const uint16_t*>(sinCpu.data());

    const auto* refC =
        static_cast<const uint16_t*>(allCos.data());

    const auto* refS =
        static_cast<const uint16_t*>(allSin.data());

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < S; ++t) {
            for (int64_t d = 0; d < halfD; ++d) {

                const int64_t dst =
                    (b * S + t) * halfD + d;

                const int64_t src =
                    (start + t) * halfD + d;

                check(
                    c[dst] == refC[src],
                    "COS gather mismatch");

                check(
                    s[dst] == refS[src],
                    "SIN gather mismatch");
            }
        }
    }

    std::cout
        << "[PASS] Gather start=" << start
        << " B=" << B << " S=" << S << '\n';
}

void fillTensor(Tensor& tensor, int seed)
{
    auto* ptr =
        static_cast<__half*>(tensor.data());

    for (std::size_t i = 0; i < tensor.numel(); ++i) {
        const int value =
            static_cast<int>((i * 13 + seed) % 97) - 48;

        ptr[i] = __float2half_rn(value * 0.03125f);
    }
}

// 参考实现：每一步 FP16 运算都进行舍入
float roundedHalf(float value)
{
    return __half2float(
        __float2half_rn(value));
}

void compareRotation(
    const Tensor& input,
    const Tensor& output,
    const Tensor& cos,
    const Tensor& sin,
    const std::string& name)
{
    const int64_t T = input.shape()[0];
    const int64_t H = input.shape()[1];
    const int64_t D = input.shape()[2];

    const int64_t halfD = D / 2;

    const auto* x =
        static_cast<const __half*>(input.data());

    const auto* y =
        static_cast<const __half*>(output.data());

    const auto* c =
        static_cast<const __half*>(cos.data());

    const auto* s =
        static_cast<const __half*>(sin.data());

    float maxError = 0.0f;

    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t i = 0; i < halfD; ++i) {

                const int64_t idx =
                    (t * H + h) * D + i;

                const int64_t cs =
                    t * halfD + i;

                const float x0 = __half2float(x[idx]);

                const float x1 =
                    __half2float(x[idx + halfD]);

                const float cv = __half2float(c[cs]);
                const float sv = __half2float(s[cs]);

                const float ref0 = roundedHalf(
                    roundedHalf(x0 * cv) -
                    roundedHalf(x1 * sv));

                const float ref1 = roundedHalf(
                    roundedHalf(x1 * cv) +
                    roundedHalf(x0 * sv));

                const float error0 = std::abs(
                    __half2float(y[idx]) - ref0);

                const float error1 = std::abs(
                    __half2float(y[idx + halfD]) - ref1);

                maxError = std::max(
                    maxError,
                    std::max(error0, error1));
            }
        }
    }

    check(maxError == 0.0f,
          name + ": rotation mismatch");

    std::cout
        << "[PASS] " << name
        << ", max_error=" << maxError << '\n';
}

// 联合执行 RoPE Table Gather 和原有 RoPE 算子
void testRotation(
    const RopeTable& table,
    int64_t start,
    int64_t B,
    int64_t S,
    const CudaContext& context)
{
    const int64_t T = B * S;
    const int64_t D = table.headDim();

    const Device device = context.device();

    Tensor qCpu(
        {T, 14, D}, DType::FP16, Device::cpu());

    Tensor kCpu(
        {T, 2, D}, DType::FP16, Device::cpu());

    fillTensor(qCpu, 7);
    fillTensor(kCpu, 19);

    Tensor q = qCpu.to(device);
    Tensor k = kCpu.to(device);

    Tensor cos({T, D / 2}, DType::FP16, device);
    Tensor sin({T, D / 2}, DType::FP16, device);

    Tensor qOut({T, 14, D}, DType::FP16, device);
    Tensor kOut({T, 2, D}, DType::FP16, device);

    // 两个算子使用同一 CUDA Stream
    table.gather(
        start, B, S, cos, sin, context);

    ops::rope(
        q, k, cos, sin, qOut, kOut, context);

    context.synchronize();

    Tensor cCpu = cos.to(Device::cpu());
    Tensor sCpu = sin.to(Device::cpu());

    Tensor qoCpu = qOut.to(Device::cpu());
    Tensor koCpu = kOut.to(Device::cpu());

    compareRotation(
        qCpu, qoCpu, cCpu, sCpu,
        "Integrated Q RoPE");

    compareRotation(
        kCpu, koCpu, cCpu, sCpu,
        "Integrated K RoPE");
}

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

void testInvalid(
    const ModelConfig& config,
    const RopeTable& table,
    const CudaContext& context)
{
    const int64_t halfD = config.headDim / 2;

    Tensor cos(
        {1, halfD},
        DType::FP16,
        context.device());

    Tensor sin(
        {1, halfD},
        DType::FP16,
        context.device());

    Tensor wrong(
        {1, halfD + 1},
        DType::FP16,
        context.device());

    Tensor wrongDtype(
        {1, halfD},
        DType::FP32,
        context.device());

    Tensor cpu(
        {1, halfD},
        DType::FP16,
        Device::cpu());

    expectInvalid([&]() {
        RopeTable invalid(config, 0, context.device());
    }, "Reject zero capacity");

    expectInvalid([&]() {
        RopeTable invalid(
            config,
            config.maxPositionEmbeddings + 1,
            context.device());
    }, "Reject excessive capacity");

    expectInvalid([&]() {
        table.gather(-1, 1, 1, cos, sin, context);
    }, "Reject negative position");

    expectInvalid([&]() {
        table.gather(
            table.capacity(), 1, 1,
            cos, sin, context);
    }, "Reject position overflow");

    expectInvalid([&]() {
        table.gather(
            table.capacity() - 1, 1, 2,
            cos, sin, context);
    }, "Reject sequence overflow");

    expectInvalid([&]() {
        table.gather(0, 0, 1, cos, sin, context);
    }, "Reject zero batch");

    expectInvalid([&]() {
        table.gather(0, 1, 0, cos, sin, context);
    }, "Reject zero sequence");

    expectInvalid([&]() {
        table.gather(0, 1, 1, wrong, sin, context);
    }, "Reject wrong output shape");

    expectInvalid([&]() {
        table.gather(0, 1, 1, wrongDtype, sin, context);
    }, "Reject wrong dtype");

    expectInvalid([&]() {
        table.gather(0, 1, 1, cos, cpu, context);
    }, "Reject CPU output");

    expectInvalid([&]() {
        table.gather(0, 1, 1, cos, cos, context);
    }, "Reject aliased outputs");
}

int main(int argc, char** argv)
{
    if (argc != 3) {
        return 1;
    }

    try {
        const ModelConfig config =
            loadModelConfig(argv[1]);

        const std::string mode = argv[2];

        if (mode != "--quick" &&
            mode != "--full" &&
            mode != "--dump") {
            throw std::runtime_error("Unknown test mode");
        }

        CudaContext context(Device::cuda());

        const int64_t capacity =
            mode == "--quick"
                ? 1024
                : config.maxPositionEmbeddings;

        RopeTable table(
            config, capacity, context.device());

        // 输出完整 Table，供 Python 参考测试
        if (mode == "--dump") {
            Tensor cos =
                table.cosTable().to(Device::cpu());

            Tensor sin =
                table.sinTable().to(Device::cpu());

            std::cout.write(
                static_cast<const char*>(cos.data()),
                static_cast<std::streamsize>(cos.nbytes()));

            std::cout.write(
                static_cast<const char*>(sin.data()),
                static_cast<std::streamsize>(sin.nbytes()));

            return std::cout ? 0 : 1;
        }

        check(
            table.capacity() == capacity,
            "Capacity mismatch");

        check(
            table.headDim() == config.headDim,
            "Head dimension mismatch");

        testGather(table, 0, 1, 256, context);
        testGather(table, 17, 2, 37, context);
        testGather(table, 256, 4, 1, context);

        testGather(
            table,
            capacity - 1,
            2, 1, context);

        testRotation(table, 256, 1, 1, context);

        testRotation(table, 100, 2, 129, context);

        testInvalid(config, table, context);

        if (mode == "--full") {
            testGather(
                table, 4096, 2, 513, context);

            testGather(
                table, 8192, 4, 1, context);

            testGather(
                table,
                capacity - 256,
                2, 256, context);

            testRotation(
                table, 4096, 1, 512, context);

            testRotation(
                table,
                capacity - 1,
                4, 1, context);
        }

        std::cout
            << "[PASS] All RoPE Table tests passed\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] "
                  << e.what() << '\n';

        return 1;
    }
}
