#include "minillm/operators.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace minillm;

void check(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// 初始化原始 16 位测试数据
void fillTensor(Tensor& tensor, uint16_t seed)
{
    auto* ptr =
        static_cast<uint16_t*>(tensor.data());

    for (std::size_t i = 0; i < tensor.numel(); ++i) {
        ptr[i] = static_cast<uint16_t>(
            i * 73 + seed);
    }
}

// 检查 GPU 输出与 CPU 参考结果是否逐字节一致
void compare(
    const Tensor& actual,
    const Tensor& expected,
    const std::string& name)
{
    Tensor cpu = actual.to(Device::cpu());

    check(
        cpu.shape() == expected.shape(),
        name + ": shape mismatch");

    check(
        cpu.nbytes() == expected.nbytes(),
        name + ": size mismatch");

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
// BSHD 与 BHSD 双向转换
// ============================================================

void testLayout(
    int64_t B,
    int64_t S,
    int64_t H,
    int64_t D,
    const CudaContext& context)
{
    const auto device = context.device();

    Tensor bshdCpu(
        {B, S, H, D},
        DType::FP16,
        Device::cpu());

    Tensor bhsdRef(
        {B, H, S, D},
        DType::FP16,
        Device::cpu());

    fillTensor(bshdCpu, 13);

    const auto* source =
        static_cast<const uint16_t*>(bshdCpu.data());

    auto* reference =
        static_cast<uint16_t*>(bhsdRef.data());

    // CPU 参考实现：BSHD -> BHSD
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t d = 0; d < D; ++d) {

                    const int64_t src =
                        ((b * S + s) * H + h) * D + d;

                    const int64_t dst =
                        ((b * H + h) * S + s) * D + d;

                    reference[dst] = source[src];
                }
            }
        }
    }

    Tensor input = bshdCpu.to(device);

    Tensor converted(
        {B, H, S, D}, DType::FP16, device);

    Tensor restored(
        {B, S, H, D}, DType::FP16, device);

    // 同一 Stream 中连续执行，不提前同步
    ops::bshdToBhsd(
        input, converted, context);

    ops::bhsdToBshd(
        converted, restored, context);

    context.synchronize();

    const std::string suffix =
        " B=" + std::to_string(B) +
        " S=" + std::to_string(S) +
        " H=" + std::to_string(H) +
        " D=" + std::to_string(D);

    compare(
        converted,
        bhsdRef,
        "BSHD -> BHSD" + suffix);

    compare(
        restored,
        bshdCpu,
        "Roundtrip" + suffix);

    // 单独构造 BHSD 数据，独立验证反向转换
    Tensor bhsdCpu(
        {B, H, S, D},
        DType::FP16,
        Device::cpu());

    Tensor bshdRef(
        {B, S, H, D},
        DType::FP16,
        Device::cpu());

    fillTensor(bhsdCpu, 97);

    const auto* reverseSource =
        static_cast<const uint16_t*>(bhsdCpu.data());

    auto* reverseReference =
        static_cast<uint16_t*>(bshdRef.data());

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t d = 0; d < D; ++d) {

                    const int64_t src =
                        ((b * H + h) * S + s) * D + d;

                    const int64_t dst =
                        ((b * S + s) * H + h) * D + d;

                    reverseReference[dst] =
                        reverseSource[src];
                }
            }
        }
    }

    Tensor reverseInput = bhsdCpu.to(device);

    ops::bhsdToBshd(
        reverseInput, restored, context);

    context.synchronize();

    compare(
        restored,
        bshdRef,
        "BHSD -> BSHD" + suffix);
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
    const auto device = context.device();

    Tensor input(
        {1, 3, 2, 64},
        DType::FP16, device);

    Tensor output(
        {1, 2, 3, 64},
        DType::FP16, device);

    Tensor wrongShape(
        {1, 3, 2, 64},
        DType::FP16, device);

    Tensor wrongDtype(
        {1, 2, 3, 64},
        DType::FP32, device);

    Tensor wrongRank(
        {1, 6, 64},
        DType::FP16, device);

    Tensor cpu(
        {1, 3, 2, 64},
        DType::FP16, Device::cpu());

    Tensor alias(
        {1, 3, 3, 64},
        DType::FP16, device);

    expectInvalid([&]() {
        ops::bshdToBhsd(
            input, wrongShape, context);
    }, "Reject invalid output shape");

    expectInvalid([&]() {
        ops::bshdToBhsd(
            input, wrongDtype, context);
    }, "Reject invalid output dtype");

    expectInvalid([&]() {
        ops::bshdToBhsd(
            wrongRank, output, context);
    }, "Reject invalid rank");

    expectInvalid([&]() {
        ops::bshdToBhsd(
            cpu, output, context);
    }, "Reject CPU tensor");

    expectInvalid([&]() {
        ops::bshdToBhsd(
            alias, alias, context);
    }, "Reject nontrivial in-place transpose");

    // S=H=1 时原地操作相当于不执行任何操作
    Tensor trivial(
        {1, 1, 1, 64},
        DType::FP16, device);

    ops::bshdToBhsd(
        trivial, trivial, context);

    std::cout << "[PASS] Trivial layout alias\n";
}

int main(int argc, char** argv)
{
    try {
        const bool full =
            argc > 1 &&
            std::string(argv[1]) == "--full";

        CudaContext context(Device::cuda());

        // 快速测试
        testLayout(1, 3, 2, 64, context);
        testLayout(2, 5, 3, 33, context);
        testLayout(1, 1, 14, 64, context);

        testInvalid(context);

        if (full) {
            // Qwen2.5 Query Head
            testLayout(1, 256, 14, 64, context);
            testLayout(1, 512, 14, 64, context);
            testLayout(2, 513, 14, 64, context);

            // Qwen2.5 KV Head
            testLayout(1, 256, 2, 64, context);
            testLayout(2, 1024, 2, 64, context);
            testLayout(4, 37, 2, 64, context);

            // Decode
            testLayout(4, 1, 14, 64, context);
            testLayout(4, 1, 2, 64, context);

            // 单 Head 与空 Tensor
            testLayout(2, 17, 1, 64, context);
            testLayout(2, 0, 14, 64, context);
            testLayout(0, 32, 2, 64, context);

            // 非标准维度
            testLayout(1, 7, 3, 1, context);
            testLayout(2, 11, 5, 7, context);
            testLayout(2, 13, 3, 65, context);
            testLayout(1, 17, 4, 128, context);
        }

        context.synchronize();

        std::cout
            << "[PASS] All layout tests passed\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] "
                  << e.what() << '\n';

        return 1;
    }
}
