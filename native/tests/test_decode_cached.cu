#include "minillm/operators.h"
#include "minillm/kv_cache.h"

#include <cuda_fp16.h>

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace minillm;

constexpr int64_t D = 64;

void check(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void fillTensor(Tensor& tensor, int seed)
{
    auto* ptr =
        static_cast<__half*>(tensor.data());

    for (std::size_t i = 0; i < tensor.numel(); ++i) {
        const int value =
            static_cast<int>((i * 37 + seed) % 127) - 63;

        ptr[i] = __float2half_rn(value / 64.0f);
    }
}

// 从紧凑矩阵构造带有额外容量的 KV 数据
Tensor makePadded(
    const Tensor& compact,
    int64_t capacity,
    float paddingValue)
{
    const int64_t B = compact.shape()[0];
    const int64_t H = compact.shape()[1];
    const int64_t S = compact.shape()[2];

    Tensor padded(
        {B, H, capacity, D},
        DType::FP16,
        Device::cpu());

    auto* dst =
        static_cast<__half*>(padded.data());

    const auto* src =
        static_cast<const __half*>(compact.data());

    // 未使用区域填充特殊数值，用于检测错误读取
    for (std::size_t i = 0; i < padded.numel(); ++i) {
        dst[i] = __float2half_rn(paddingValue);
    }

    // 将每个 Head 的有效数据复制到正确的位置
    for (int64_t group = 0; group < B * H; ++group) {
        std::memcpy(
            dst + group * capacity * D,
            src + group * S * D,
            S * D * sizeof(__half));
    }

    return padded;
}

// 比较紧凑布局与固定容量布局的计算结果
void compareDecode(
    const Tensor& q,
    const Tensor& compactK,
    const Tensor& compactV,
    const Tensor& cachedK,
    const Tensor& cachedV,
    int64_t S,
    const CudaContext& context)
{
    const int64_t B = q.shape()[0];

    const int64_t H_Q = q.shape()[1];

    const int64_t H_KV = compactK.shape()[1];

    Tensor reference(
        q.shape(),
        DType::FP16,
        context.device());

    Tensor actual(
        q.shape(),
        DType::FP16,
        context.device());

    // Workspace 仍根据有效长度计算
    const std::size_t workspaceBytes =
        ops::decodeAttentionWorkspaceBytes(
            B, H_Q, H_KV, S);

    Buffer workspace(
        workspaceBytes,
        context.device());

    // 原有紧凑布局接口
    ops::decodeAttention(
        q,
        compactK,
        compactV,
        reference,
        workspace,
        context);

    // 新增固定容量接口
    ops::decodeAttentionCached(
        q,
        cachedK,
        cachedV,
        actual,
        S,
        workspace,
        context);

    context.synchronize();

    Tensor refCpu = reference.to(Device::cpu());
    Tensor actCpu = actual.to(Device::cpu());

    check(
        std::memcmp(
            refCpu.data(),
            actCpu.data(),
            refCpu.nbytes()) == 0,
        "Cached Decode output mismatch");
}

// ============================================================
// 固定容量专项测试
// ============================================================

void testCached(
    int64_t B,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S,
    int64_t capacity,
    const CudaContext& context)
{
    Tensor qCpu(
        {B, H_Q, 1, D},
        DType::FP16,
        Device::cpu());

    Tensor kCpu(
        {B, H_KV, S, D},
        DType::FP16,
        Device::cpu());

    Tensor vCpu(
        {B, H_KV, S, D},
        DType::FP16,
        Device::cpu());

    fillTensor(qCpu, 11);
    fillTensor(kCpu, 29);
    fillTensor(vCpu, 47);

    // Capacity 后面的区域不应参与计算
    Tensor paddedK = makePadded(
        kCpu, capacity, 32.0f);

    Tensor paddedV = makePadded(
        vCpu, capacity, -77.0f);

    Tensor q = qCpu.to(context.device());

    Tensor k = kCpu.to(context.device());
    Tensor v = vCpu.to(context.device());

    Tensor cacheK = paddedK.to(context.device());
    Tensor cacheV = paddedV.to(context.device());

    compareDecode(
        q, k, v,
        cacheK, cacheV,
        S, context);

    std::cout
        << "[PASS] Cached Decode"
        << " B=" << B
        << " H_Q=" << H_Q
        << " H_KV=" << H_KV
        << " S=" << S
        << " Capacity=" << capacity
        << ", exact match\n";
}

// ============================================================
// 真实 KVCache 类的联合测试
// ============================================================

// 截取 CPU Tensor 的序列区间
Tensor sliceSequence(
    const Tensor& source,
    int64_t start,
    int64_t length)
{
    const int64_t B = source.shape()[0];
    const int64_t H = source.shape()[1];
    const int64_t total = source.shape()[2];

    Tensor output(
        {B, H, length, D},
        DType::FP16,
        Device::cpu());

    const auto* src =
        static_cast<const __half*>(source.data());

    auto* dst =
        static_cast<__half*>(output.data());

    for (int64_t group = 0; group < B * H; ++group) {
        std::memcpy(
            dst + group * length * D,
            src + (group * total + start) * D,
            length * D * sizeof(__half));
    }

    return output;
}

void testRealCache(const CudaContext& context)
{
    constexpr int64_t B = 2;
    constexpr int64_t H_Q = 14;
    constexpr int64_t H_KV = 2;

    constexpr int64_t capacity = 512;
    constexpr int64_t total = 259;

    ModelConfig config;

    config.numHiddenLayers = 2;
    config.numKeyValueHeads = H_KV;
    config.headDim = D;
    config.maxPositionEmbeddings = capacity;

    KVCache cache(
        config, B, capacity, context);

    Tensor qCpu(
        {B, H_Q, 1, D},
        DType::FP16,
        Device::cpu());

    Tensor allK(
        {B, H_KV, total, D},
        DType::FP16,
        Device::cpu());

    Tensor allV(
        {B, H_KV, total, D},
        DType::FP16,
        Device::cpu());

    fillTensor(qCpu, 7);
    fillTensor(allK, 17);
    fillTensor(allV, 31);

    Tensor q =
        qCpu.to(context.device());

    // 一次 Prefill 追加，三次 Decode 追加
    const int64_t steps[] = {256, 1, 1, 1};

    for (const int64_t stepSize : steps) {
        const int64_t start = cache.seqLen();

        const int64_t valid = start + stepSize;

        Tensor newK =
            sliceSequence(allK, start, stepSize)
            .to(context.device());

        Tensor newV =
            sliceSequence(allV, start, stepSize)
            .to(context.device());

        Tensor compactK =
            sliceSequence(allK, 0, valid)
            .to(context.device());

        Tensor compactV =
            sliceSequence(allV, 0, valid)
            .to(context.device());

        cache.beginStep(stepSize);

        for (int64_t layer = 0;
             layer < cache.numLayers();
             ++layer)
        {
            cache.append(
                layer, newK, newV, context);

            check(
                cache.layerLength(layer) == valid,
                "Incorrect layer KV length");

            // 当前层追加完毕即可读取，不需要等待所有层提交
            compareDecode(
                q,
                compactK,
                compactV,
                cache.key(layer),
                cache.value(layer),
                cache.layerLength(layer),
                context);
        }

        cache.commitStep();

        check(
            cache.seqLen() == valid,
            "Incorrect committed KV length");

        std::cout
            << "[PASS] Real KV Cache integration"
            << " valid=" << valid
            << " capacity=" << capacity << '\n';
    }
}

// ============================================================
// 非法参数检查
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

    Tensor q({1, 14, 1, D}, DType::FP16, device);

    Tensor k({1, 2, 64, D}, DType::FP16, device);

    Tensor v({1, 2, 64, D}, DType::FP16, device);

    Tensor o({1, 14, 1, D}, DType::FP16, device);

    Buffer workspace(
        ops::decodeAttentionWorkspaceBytes(
            1, 14, 2, 33),
        device);

    expectInvalid([&]() {
        ops::decodeAttentionCached(
            q, k, v, o, 0, workspace, context);
    }, "Reject zero valid length");

    expectInvalid([&]() {
        ops::decodeAttentionCached(
            q, k, v, o, -1, workspace, context);
    }, "Reject negative valid length");

    expectInvalid([&]() {
        ops::decodeAttentionCached(
            q, k, v, o, 65, workspace, context);
    }, "Reject valid length exceeding capacity");

    Buffer insufficient(1, device);

    expectInvalid([&]() {
        ops::decodeAttentionCached(
            q, k, v, o, 33, insufficient, context);
    }, "Reject insufficient workspace");
}

int main(int argc, char** argv)
{
    try {
        const bool full =
            argc > 1 &&
            std::string(argv[1]) == "--full";

        CudaContext context(Device::cuda());

        // 覆盖四条主要执行路径
        testCached(1, 14, 2, 17, 128, context);
        testCached(1, 14, 2, 129, 256, context);
        testCached(1, 14, 2, 513, 1024, context);
        testCached(1, 14, 2, 2048, 4096, context);

        // Tile Aligned 路径
        testCached(1, 14, 2, 4097, 4352, context);

        testInvalid(context);

        if (full) {
            // Batch = 1
            testCached(1, 14, 2, 1, 4096, context);
            testCached(1, 14, 2, 32, 97, context);
            testCached(1, 14, 2, 33, 129, context);
            testCached(1, 14, 2, 256, 257, context);
            testCached(1, 14, 2, 257, 512, context);
            testCached(1, 14, 2, 1025, 2049, context);
            testCached(1, 14, 2, 4096, 8192, context);
            testCached(1, 14, 2, 4160, 8192, context);
            testCached(1, 14, 2, 4161, 8192, context);

            // Batch = 2
            testCached(2, 14, 2, 48, 512, context);
            testCached(2, 14, 2, 49, 513, context);
            testCached(2, 14, 2, 257, 1024, context);
            testCached(2, 14, 2, 513, 1025, context);
            testCached(2, 14, 2, 2049, 4096, context);
            testCached(2, 14, 2, 3072, 4097, context);

            // Batch = 4
            testCached(4, 14, 2, 48, 128, context);
            testCached(4, 14, 2, 49, 256, context);
            testCached(4, 14, 2, 1025, 2048, context);

            // 非默认 GQA 配置和 Batch
            testCached(3, 14, 2, 129, 512, context);
            testCached(2, 4, 1, 65, 128, context);
            testCached(2, 4, 2, 129, 257, context);

            // 容量正好等于有效长度
            testCached(1, 14, 2, 257, 257, context);

            testRealCache(context);
        }

        std::cout
            << "[PASS] All cached Decode tests passed\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] "
                  << e.what() << '\n';

        return 1;
    }
}
