#include "minillm/kv_cache.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>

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

void fillTensor(Tensor& tensor, uint16_t seed)
{
    auto* data =
        static_cast<uint16_t*>(tensor.data());

    for (std::size_t i = 0; i < tensor.numel(); ++i) {
        data[i] = static_cast<uint16_t>(
            seed + i * 73);
    }
}

// 将本轮 K 或 V 写入 CPU 参考 Cache
void updateReference(
    std::vector<uint16_t>& reference,
    const Tensor& source,
    int64_t start,
    int64_t capacity)
{
    const int64_t B = source.shape()[0];
    const int64_t H = source.shape()[1];
    const int64_t S = source.shape()[2];
    const int64_t D = source.shape()[3];

    const auto* ptr =
        static_cast<const uint16_t*>(source.data());

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t d = 0; d < D; ++d) {

                    const int64_t src =
                        ((b * H + h) * S + s) * D + d;

                    const int64_t dst =
                        ((b * H + h) * capacity +
                         start + s) * D + d;

                    reference[dst] = ptr[src];
                }
            }
        }
    }
}

// 仅复制并验证 KV Cache 的有效数据
void compareValid(
    const Tensor& tensor,
    const std::vector<uint16_t>& reference,
    int64_t validLength)
{
    if (validLength == 0) {
        return;
    }

    const int64_t B = tensor.shape()[0];
    const int64_t H = tensor.shape()[1];
    const int64_t C = tensor.shape()[2];
    const int64_t D = tensor.shape()[3];

    const std::size_t rows = B * H;

    // 每个 Head 中的有效数据宽度
    const std::size_t width =
        static_cast<std::size_t>(validLength * D)
        * sizeof(uint16_t);

    // Cache 中相邻 Head 之间的实际字节步长
    const std::size_t pitch =
        static_cast<std::size_t>(C * D)
        * sizeof(uint16_t);

    std::vector<uint16_t> actual(
        rows * validLength * D);

    ScopedCudaDevice guard(tensor.device().index());

    // 不读取尚未使用的 Cache 区域
    CUDA_CHECK(cudaMemcpy2D(
        actual.data(),
        width,
        tensor.data(),
        pitch,
        width,
        rows,
        cudaMemcpyDeviceToHost));

    for (std::size_t i = 0; i < rows; ++i) {
        const auto* expected =
            reference.data() + i * C * D;

        const auto* result =
            actual.data() + i * validLength * D;

        check(
            std::memcmp(result, expected, width) == 0,
            "KV Cache data mismatch");
    }
}

void testCache(
    ModelConfig config,
    int64_t B,
    int64_t C,
    int64_t numLayers,
    const std::vector<int64_t>& steps,
    const CudaContext& context)
{
    config.numHiddenLayers = numLayers;

    const int64_t H = config.numKeyValueHeads;
    const int64_t D = config.headDim;

    KVCache cache(config, B, C, context);

    const std::size_t layerElements =
        static_cast<std::size_t>(B * H * C * D);

    const std::size_t expectedBytes =
        layerElements * numLayers * 2 * sizeof(uint16_t);

    check(
        cache.allocatedBytes() == expectedBytes,
        "Incorrect cache allocation size");

    std::vector<const void*> keyAddresses;
    std::vector<const void*> valueAddresses;

    std::vector<std::vector<uint16_t>> refK(
        numLayers,
        std::vector<uint16_t>(layerElements));

    std::vector<std::vector<uint16_t>> refV(
        numLayers,
        std::vector<uint16_t>(layerElements));

    for (int64_t layer = 0; layer < numLayers; ++layer) {
        keyAddresses.push_back(cache.key(layer).data());

        valueAddresses.push_back(cache.value(layer).data());
    }

    // 在已经分配的显存上执行一轮完整更新
    auto runStep = [&](int64_t S, int seed)
    {
        const int64_t oldLength = cache.seqLen();

        cache.beginStep(S);

        // 保留源 Tensor，直到 Stream 中的复制全部完成
        std::vector<Tensor> gpuK;
        std::vector<Tensor> gpuV;

        gpuK.reserve(numLayers);
        gpuV.reserve(numLayers);

        for (int64_t layer = 0;
             layer < numLayers;
             ++layer)
        {
            const std::vector<int64_t> shape = {
                B, H, S, D
            };

            Tensor kCpu(
                shape, DType::FP16, Device::cpu());

            Tensor vCpu(
                shape, DType::FP16, Device::cpu());

            fillTensor(
                kCpu,
                static_cast<uint16_t>(seed + layer * 31));

            fillTensor(
                vCpu,
                static_cast<uint16_t>(seed + layer * 31 + 17));

            updateReference(
                refK[layer], kCpu, oldLength, C);

            updateReference(
                refV[layer], vCpu, oldLength, C);

            gpuK.push_back(kCpu.to(context.device()));
            gpuV.push_back(vCpu.to(context.device()));

            cache.append(
                layer,
                gpuK.back(),
                gpuV.back(),
                context);

            // 全局序列长度此时不能改变
            check(
                cache.seqLen() == oldLength,
                "Global length updated too early");

            // 当前层应该已经包含本轮新 Token
            check(
                cache.layerLength(layer) == oldLength + S,
                "Incorrect layer length");

            if (layer + 1 < numLayers) {
                check(
                    cache.layerLength(layer + 1) == oldLength,
                    "Future layer length updated too early");
            }
        }

        cache.commitStep();

        check(
            cache.seqLen() == oldLength + S,
            "Incorrect committed length");

        check(
            !cache.stepActive(),
            "Step remained active after commit");

        context.synchronize();

        // 检查每一层的全部历史有效数据
        for (int64_t layer = 0;
             layer < numLayers;
             ++layer)
        {
            check(
                cache.key(layer).data() ==
                    keyAddresses[layer],
                "K Cache storage changed");

            check(
                cache.value(layer).data() ==
                    valueAddresses[layer],
                "V Cache storage changed");

            compareValid(
                cache.key(layer),
                refK[layer],
                cache.seqLen());

            compareValid(
                cache.value(layer),
                refV[layer],
                cache.seqLen());
        }

        check(
            cache.allocatedBytes() == expectedBytes,
            "Cache allocation size changed");

        std::cout
            << "[PASS] Append B=" << B
            << " capacity=" << C
            << " layers=" << numLayers
            << " added=" << S
            << " valid=" << cache.seqLen()
            << '\n';
    };

    int seed = 100;

    for (const int64_t S : steps) {
        runStep(S, seed);
        seed += 300;
    }

    // Reset 不应释放原来的显存
    cache.reset();

    check(
        cache.seqLen() == 0,
        "Reset length mismatch");

    check(
        !cache.stepActive(),
        "Reset left active step");

    for (int64_t layer = 0;
         layer < numLayers;
         ++layer)
    {
        check(
            cache.key(layer).data() ==
                keyAddresses[layer],
            "Reset reallocated K Cache");

        check(
            cache.value(layer).data() ==
                valueAddresses[layer],
            "Reset reallocated V Cache");

        check(
            cache.layerLength(layer) == 0,
            "Reset layer length mismatch");
    }

    // 使用原来的显存重新执行推理
    runStep(1, 9000);

    std::cout
        << "[PASS] Reset and memory reuse\n";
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
    ModelConfig config,
    const CudaContext& context)
{
    config.numHiddenLayers = 2;

    KVCache cache(config, 1, 4, context);

    const auto device = context.device();

    const int64_t H = config.numKeyValueHeads;
    const int64_t D = config.headDim;

    Tensor k({1, H, 1, D}, DType::FP16, device);
    Tensor v({1, H, 1, D}, DType::FP16, device);

    Tensor kCpu(
        {1, H, 1, D},
        DType::FP16,
        Device::cpu());

    fillTensor(kCpu, 33);
    k.copyFrom(kCpu);
    v.copyFrom(kCpu);

    Tensor wrongShape(
        {1, H, 2, D},
        DType::FP16, device);

    Tensor wrongDtype(
        {1, H, 1, D},
        DType::FP32, device);

    CudaContext otherContext(device);

    expectInvalid([&]() {
        KVCache bad(config, 0, 4, context);
    }, "Reject zero batch size");

    expectInvalid([&]() {
        KVCache bad(config, 1, 0, context);
    }, "Reject zero capacity");

    expectInvalid([&]() {
        cache.beginStep(5);
    }, "Reject capacity overflow");

    expectInvalid([&]() {
        cache.beginStep(0);
    }, "Reject zero tokens");

    expectInvalid([&]() {
        cache.append(0, k, v, context);
    }, "Reject append without active step");

    expectInvalid([&]() {
        cache.commitStep();
    }, "Reject commit without active step");

    cache.beginStep(1);

    expectInvalid([&]() {
        cache.beginStep(1);
    }, "Reject nested step");

    expectInvalid([&]() {
        cache.append(1, k, v, context);
    }, "Reject out-of-order layer");

    expectInvalid([&]() {
        cache.append(0, wrongShape, v, context);
    }, "Reject wrong KV shape");

    expectInvalid([&]() {
        cache.append(0, wrongDtype, v, context);
    }, "Reject wrong KV dtype");

    expectInvalid([&]() {
        cache.append(0, kCpu, v, context);
    }, "Reject CPU KV input");

    expectInvalid([&]() {
        cache.append(0, k, v, otherContext);
    }, "Reject different CUDA Stream");

    cache.append(0, k, v, context);

    expectInvalid([&]() {
        cache.append(0, k, v, context);
    }, "Reject repeated layer");

    expectInvalid([&]() {
        cache.commitStep();
    }, "Reject premature commit");

    cache.abortStep();

    check(
        cache.seqLen() == 0 &&
        cache.layerLength(0) == 0 &&
        cache.layerLength(1) == 0 &&
        !cache.stepActive(),
        "Abort failed to roll back logical state");

    std::cout << "[PASS] Abort incomplete step\n";

    // 取消之后重新开始，覆盖之前未提交的数据
    cache.beginStep(1);

    cache.append(0, k, v, context);
    cache.append(1, k, v, context);

    cache.commitStep();

    check(
        cache.seqLen() == 1,
        "Commit after abort failed");

    context.synchronize();

    expectInvalid([&]() {
        cache.key(-1);
    }, "Reject negative layer index");

    expectInvalid([&]() {
        cache.value(2);
    }, "Reject invalid layer index");

    expectInvalid([&]() {
        cache.beginStep(4);
    }, "Reject overflow after commit");

    std::cout << "[PASS] All KV Cache invalid-input tests\n";
}

int main(int argc, char** argv)
{
    if (argc != 3) {
        return 1;
    }

    try {
        ModelConfig config = loadModelConfig(argv[1]);

        const bool full =
            std::string(argv[2]) == "--full";

        CudaContext context(Device::cuda());

        // 快速测试：填满整个 Cache
        testCache(
            config, 1, 7, 2,
            {3, 1, 1, 2},
            context);

        testCache(
            config, 2, 13, 2,
            {5, 1, 1, 6},
            context);

        testInvalid(config, context);

        if (full) {
            // 实际24层模型配置
            testCache(
                config,
                1,
                512,
                config.numHiddenLayers,
                {256, 1, 1, 1},
                context);

            testCache(
                config,
                2,
                512,
                config.numHiddenLayers,
                {37, 1, 1, 1},
                context);

            // 多 Batch 与较长序列
            testCache(
                config,
                4,
                1025,
                2,
                {1024, 1},
                context);
        }

        context.synchronize();

        std::cout
            << "[PASS] All KV Cache tests passed\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] "
                  << e.what() << '\n';
        return 1;
    }
}
