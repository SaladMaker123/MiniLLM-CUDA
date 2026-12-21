#include "minillm/decoder_layer_workspace.h"
#include "minillm/operators.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace minillm;

namespace {

void check(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

ModelConfig makeConfig()
{
    ModelConfig config;

    config.vocabSize = 151936;
    config.hiddenSize = 896;
    config.intermediateSize = 4864;
    config.numHiddenLayers = 24;

    config.numAttentionHeads = 14;
    config.numKeyValueHeads = 2;

    config.headDim = 64;
    config.groupSize = 7;

    config.maxPositionEmbeddings = 32768;
    config.rmsNormEps = 1e-6;
    config.ropeTheta = 1000000.0;

    config.tieWordEmbeddings = true;

    return config;
}

void checkTensor(
    const Tensor& tensor,
    const std::vector<int64_t>& shape,
    const CudaContext& context)
{
    check(tensor.shape() == shape,
          "Incorrect workspace tensor shape");

    check(tensor.dtype() == DType::FP16,
          "Incorrect workspace dtype");

    check(tensor.device() == context.device(),
          "Incorrect workspace device");

    check(tensor.isContiguous(),
          "Workspace tensor is not contiguous");

    check(tensor.data() != nullptr,
          "Workspace tensor has no storage");
}

void zeroTensor(
    Tensor& tensor,
    const CudaContext& context)
{
    CUDA_CHECK(cudaMemsetAsync(
        tensor.data(),
        0,
        tensor.nbytes(),
        context.stream()));
}

void checkZero(const Tensor& tensor)
{
    Tensor cpu = tensor.to(Device::cpu());

    const auto* data =
        static_cast<const unsigned char*>(cpu.data());

    for (std::size_t i = 0; i < cpu.nbytes(); ++i) {
        check(data[i] == 0,
              "Expected zero tensor");
    }
}

void testWorkspace(
    int64_t B,
    int64_t S,
    int64_t C,
    const CudaContext& context)
{
    const auto config = makeConfig();

    DecoderLayerWorkspace ws(
        config, B, S, C, context);

    check(ws.batchSize() == B, "Batch mismatch");
    check(ws.seqLen() == S, "Sequence mismatch");
    check(ws.cacheCapacity() == C, "Capacity mismatch");

    check(ws.device() == context.device(),
          "Device mismatch");

    check(ws.stream() == context.stream(),
          "Stream mismatch");

    // 验证全部 Tensor 的 Shape
    checkTensor(ws.norm, {B, S, 896}, context);

    checkTensor(ws.qLinear, {B, S, 896}, context);
    checkTensor(ws.kLinear, {B, S, 128}, context);
    checkTensor(ws.vLinear, {B, S, 128}, context);

    checkTensor(ws.qRope, {B*S, 14, 64}, context);
    checkTensor(ws.kRope, {B*S, 2, 64}, context);

    checkTensor(ws.qHeads, {B, 14, S, 64}, context);
    checkTensor(ws.kHeads, {B, 2, S, 64}, context);
    checkTensor(ws.vHeads, {B, 2, S, 64}, context);

    checkTensor(ws.attention, {B, 14, S, 64}, context);
    checkTensor(ws.merged, {B, S, 896}, context);
    checkTensor(ws.projected, {B, S, 896}, context);

    checkTensor(ws.gate, {B, S, 4864}, context);
    checkTensor(ws.up, {B, S, 4864}, context);
    checkTensor(ws.activated, {B, S, 4864}, context);

    checkTensor(ws.cos, {B*S, 32}, context);
    checkTensor(ws.sin, {B*S, 32}, context);

    // 验证全部 Linear 形状所需的 Workspace
    const auto M = B * S;

    auto expectedScratch = std::max({
        ops::linearWorkspaceBytes(M, 896, 896),
        ops::linearWorkspaceBytes(M, 128, 896),
        ops::linearWorkspaceBytes(M, 4864, 896),
        ops::linearWorkspaceBytes(M, 896, 4864)
    });

    // 验证所有可能的 Decode 有效长度
    if (S == 1) {
        for (int64_t length = 1;
             length <= C;
             ++length) {

            expectedScratch = std::max(
                expectedScratch,
                ops::decodeAttentionWorkspaceBytes(
                    B, 14, 2, length));
        }
    }

    check(
        ws.scratch.bytes() == expectedScratch,
        "Incorrect scratch size");

    // 7 个 Hidden、5 个 KV、3 个 Intermediate
    // 以及 Cos / Sin 的空间
    const std::size_t expectedBytes =
        static_cast<std::size_t>(B * S) *
        (7 * 896 + 5 * 128 + 3 * 4864 + 64) *
        sizeof(uint16_t) +
        expectedScratch;

    check(
        ws.allocatedBytes() == expectedBytes,
        "Incorrect total workspace bytes");

    // 保存所有中间 Tensor 的地址
    std::vector<Tensor*> tensors = {
        &ws.norm,
        &ws.qLinear,
        &ws.kLinear,
        &ws.vLinear,
        &ws.qRope,
        &ws.kRope,
        &ws.qHeads,
        &ws.kHeads,
        &ws.vHeads,
        &ws.attention,
        &ws.merged,
        &ws.projected,
        &ws.gate,
        &ws.up,
        &ws.activated,
        &ws.cos,
        &ws.sin
    };

    std::vector<const void*> addresses;

    for (auto* tensor : tensors) {
        addresses.push_back(tensor->data());
    }

    const void* scratchAddress = ws.scratch.data();

    // 模拟多个 Transformer Layer 重复使用 Workspace
    for (int layer = 0; layer < 24; ++layer) {
        for (auto* tensor : tensors) {
            zeroTensor(*tensor, context);
        }

        if (ws.scratch.bytes() > 0) {
            CUDA_CHECK(cudaMemsetAsync(
                ws.scratch.data(),
                0,
                ws.scratch.bytes(),
                context.stream()));
        }
    }

    context.synchronize();

    for (std::size_t i = 0; i < tensors.size(); ++i) {
        check(tensors[i]->data() == addresses[i],
              "Workspace storage address changed");

        checkZero(*tensors[i]);
    }

    check(
        ws.scratch.data() == scratchAddress,
        "Scratch storage address changed");

    std::cout
        << "[PASS] Workspace"
        << " B=" << B
        << " S=" << S
        << " capacity=" << C
        << " scratch=" << ws.scratch.bytes()
        << " total_bytes=" << ws.allocatedBytes()
        << '\n';
}

// 测试真实 Linear 算子重复使用公共 Scratch
void testLinearReuse(const CudaContext& context)
{
    const auto config = makeConfig();

    DecoderLayerWorkspace ws(
        config, 1, 37, 512, context);

    Tensor qWeight(
        {896, 896}, DType::FP16, context.device());

    Tensor downWeight(
        {896, 4864}, DType::FP16, context.device());

    zeroTensor(ws.norm, context);
    zeroTensor(ws.activated, context);

    zeroTensor(qWeight, context);
    zeroTensor(downWeight, context);

    const void* address = ws.scratch.data();

    for (int i = 0; i < 3; ++i) {
        ops::linear(
            ws.norm,
            qWeight,
            nullptr,
            ws.qLinear,
            ws.scratch,
            context);

        ops::linear(
            ws.activated,
            downWeight,
            nullptr,
            ws.projected,
            ws.scratch,
            context);
    }

    context.synchronize();

    checkZero(ws.qLinear);
    checkZero(ws.projected);

    check(address == ws.scratch.data(),
          "Linear scratch was reallocated");

    std::cout << "[PASS] Linear scratch reuse\n";
}

// 测试不同有效长度的 Cached Decode 共享 Scratch
void testDecodeReuse(
    int64_t B,
    int64_t C,
    const CudaContext& context)
{
    const auto config = makeConfig();

    DecoderLayerWorkspace ws(
        config, B, 1, C, context);

    Tensor K(
        {B, 2, C, 64},
        DType::FP16, context.device());

    Tensor V(
        {B, 2, C, 64},
        DType::FP16, context.device());

    zeroTensor(ws.qHeads, context);
    zeroTensor(K, context);
    zeroTensor(V, context);

    const void* address = ws.scratch.data();

    for (int64_t length :
         std::vector<int64_t>{
             1, std::min<int64_t>(257, C), C}) {

        ops::decodeAttentionCached(
            ws.qHeads,
            K,
            V,
            ws.attention,
            length,
            ws.scratch,
            context);

        context.synchronize();

        checkZero(ws.attention);

        check(
            address == ws.scratch.data(),
            "Decode scratch was reallocated");
    }

    std::cout
        << "[PASS] Cached Decode scratch reuse"
        << " B=" << B
        << " capacity=" << C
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

    check(rejected, name);

    std::cout << "[PASS] " << name << '\n';
}

void testInvalid(const CudaContext& context)
{
    auto config = makeConfig();

    expectReject("Reject zero batch", [&] {
        DecoderLayerWorkspace ws(
            config, 0, 1, 512, context);
    });

    expectReject("Reject zero sequence", [&] {
        DecoderLayerWorkspace ws(
            config, 1, 0, 512, context);
    });

    expectReject("Reject insufficient cache capacity", [&] {
        DecoderLayerWorkspace ws(
            config, 1, 513, 512, context);
    });

    expectReject("Reject excessive cache capacity", [&] {
        DecoderLayerWorkspace ws(
            config, 1, 1, 32769, context);
    });

    expectReject("Reject invalid head dimension", [&] {
        auto invalid = config;
        invalid.headDim = 32;

        DecoderLayerWorkspace ws(
            invalid, 1, 1, 512, context);
    });

    expectReject("Reject invalid GQA configuration", [&] {
        auto invalid = config;
        invalid.numKeyValueHeads = 3;

        DecoderLayerWorkspace ws(
            invalid, 1, 1, 512, context);
    });
}

} // namespace

int main(int argc, char** argv)
{
    try {
        CudaContext context(Device::cuda());

        const bool full =
            argc > 1 &&
            std::string(argv[1]) == "--full";

        testWorkspace(1, 37, 512, context);
        testWorkspace(1, 1, 513, context);

        testLinearReuse(context);
        testDecodeReuse(1, 513, context);

        testInvalid(context);

        if (full) {
            testWorkspace(1, 256, 512, context);
            testWorkspace(2, 37, 512, context);

            testWorkspace(1, 1, 32, context);
            testWorkspace(2, 1, 4097, context);
            testWorkspace(4, 1, 32768, context);

            testDecodeReuse(2, 4097, context);
            testDecodeReuse(4, 4097, context);
        }

        std::cout
            << "[PASS] All Decoder Layer workspace tests passed\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
