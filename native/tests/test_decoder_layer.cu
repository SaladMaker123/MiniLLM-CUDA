#include "minillm/decoder_layer.h"
#include "minillm/rope_table.h"
#include "minillm/cuda_check.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace minillm;

namespace fs = std::filesystem;

namespace {

void check(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

ModelConfig makeConfig()
{
    ModelConfig c;

    c.vocabSize = 151936;
    c.hiddenSize = 896;
    c.intermediateSize = 4864;

    // 当前只测试单层 Transformer
    c.numHiddenLayers = 1;

    c.numAttentionHeads = 14;
    c.numKeyValueHeads = 2;
    c.headDim = 64;
    c.groupSize = 7;

    c.maxPositionEmbeddings = 32768;
    c.rmsNormEps = 1e-6;
    c.ropeTheta = 1000000.0;
    c.tieWordEmbeddings = true;

    return c;
}

// 生成可重复的测试数据
Tensor makeCpu(
    const std::vector<int64_t>& shape,
    uint32_t seed,
    float scale,
    float offset = 0.0f)
{
    Tensor tensor(shape, DType::FP16);

    auto* data = static_cast<__half*>(tensor.data());

    for (std::size_t i = 0; i < tensor.numel(); ++i) {
        seed = seed * 1664525u + 1013904223u;

        const int v =
            static_cast<int>((seed >> 16) % 17) - 8;

        data[i] = __float2half_rn(
            offset + static_cast<float>(v) * scale);
    }

    return tensor;
}

LayerWeights makeWeights(const CudaContext& context)
{
    LayerWeights w;

    uint32_t seed = 100;

    auto make = [&](std::vector<int64_t> shape,
                    float scale,
                    float offset = 0.0f) {

        return makeCpu(
            shape, ++seed, scale, offset
        ).to(context.device());
    };

    w.inputLayerNorm = make({896}, 0.01f, 1.0f);

    w.qWeight = make({896, 896}, 1.0f / 128);
    w.qBias = make({896}, 1.0f / 128);

    w.kWeight = make({128, 896}, 1.0f / 128);
    w.kBias = make({128}, 1.0f / 128);

    w.vWeight = make({128, 896}, 1.0f / 128);
    w.vBias = make({128}, 1.0f / 128);

    w.oWeight = make({896, 896}, 1.0f / 128);

    w.postAttentionLayerNorm =
        make({896}, 0.01f, 1.0f);

    w.gateWeight = make({4864, 896}, 1.0f / 128);
    w.upWeight = make({4864, 896}, 1.0f / 128);
    w.downWeight = make({896, 4864}, 1.0f / 128);

    return w;
}

void checkFinite(const Tensor& cpu)
{
    const auto* data =
        static_cast<const __half*>(cpu.data());

    for (std::size_t i = 0; i < cpu.numel(); ++i) {
        check(
            std::isfinite(__half2float(data[i])),
            "Non-finite Decoder Layer output");
    }
}

// 读取固定容量 Cache 的有效区间
Tensor readCache(
    const Tensor& gpu,
    int64_t length)
{
    const auto& shape = gpu.shape();

    const int64_t B = shape[0];
    const int64_t H = shape[1];
    const int64_t C = shape[2];
    const int64_t D = shape[3];

    Tensor cpu(
        {B, H, length, D}, DType::FP16);

    const std::size_t width =
        length * D * sizeof(uint16_t);

    const std::size_t pitch =
        C * D * sizeof(uint16_t);

    ScopedCudaDevice guard(gpu.device().index());

    CUDA_CHECK(cudaMemcpy2D(
        cpu.data(),
        width,
        gpu.data(),
        pitch,
        width,
        B * H,
        cudaMemcpyDeviceToHost));

    return cpu;
}

void writeTensor(
    const fs::path& path,
    const Tensor& cpu)
{
    std::ofstream file(path, std::ios::binary);

    if (!file) {
        throw std::runtime_error(
            "Cannot open fixture file");
    }

    file.write(
        static_cast<const char*>(cpu.data()),
        static_cast<std::streamsize>(cpu.nbytes()));

    check(static_cast<bool>(file),
          "Cannot write fixture file");
}

// 检查旧 KV 不会被新 Token 覆盖
void checkHistory(
    const Tensor& previous,
    const Tensor& current,
    int64_t oldLength,
    int64_t newLength,
    int64_t B)
{
    if (oldLength == 0) {
        return;
    }

    const auto* oldPtr =
        static_cast<const uint16_t*>(previous.data());

    const auto* newPtr =
        static_cast<const uint16_t*>(current.data());

    constexpr int64_t D = 64;

    for (int64_t row = 0; row < B * 2; ++row) {
        check(
            std::memcmp(
                oldPtr + row * oldLength * D,
                newPtr + row * newLength * D,
                oldLength * D * sizeof(uint16_t)) == 0,
            "Previous KV Cache data changed");
    }
}

void runCase(
    const std::string& name,
    int64_t layerId,
    int64_t B,
    int64_t promptLength,
    const ModelConfig& config,
    const LayerWeights& weights,
    const RopeTable& rope,
    const CudaContext& context,
    const fs::path& dumpRoot = {},
    std::ostream* manifest = nullptr)
{
    constexpr int64_t C = 512;

    KVCache cache(config, B, C, context);

    DecoderLayerWorkspace prefill(
        config, B, promptLength, C, context);

    DecoderLayerWorkspace decode(
        config, B, 1, C, context);

    Tensor previousK;
    Tensor previousV;

    const void* keyAddress = cache.key(0).data();
    const void* valueAddress = cache.value(0).data();

    // Prefill + 两轮 Decode
    for (int step = 0; step < 3; ++step) {

        const bool isPrefill = step == 0;

        const int64_t S =
            isPrefill ? promptLength : 1;

        auto& ws = isPrefill ? prefill : decode;

        const int64_t oldLength = cache.seqLen();

        Tensor input = makeCpu(
            {B, S, 896},
            1234 + step * 100,
            1.0f / 32);

        Tensor hidden = input.to(context.device());

        const void* address = hidden.data();
        const void* scratchAddress = ws.scratch.data();

        // 每个推理步骤只提取一次 RoPE 参数
        rope.gather(
            oldLength, B, S,
            ws.cos, ws.sin,
            context);

        cache.beginStep(S);

        try {
            decoderLayer(
                hidden,
                weights,
                config,
                cache,
                0,
                ws,
                isPrefill,
                context);

            check(
                cache.seqLen() == oldLength,
                "Global cache length changed too early");

            check(
                cache.layerLength(0) == oldLength + S,
                "Incorrect layer cache length");

            cache.commitStep();
        }
        catch (...) {
            cache.abortStep();
            throw;
        }

        context.synchronize();

        const int64_t newLength = oldLength + S;

        check(
            cache.seqLen() == newLength &&
            !cache.stepActive(),
            "Incorrect committed cache state");

        check(
            hidden.data() == address &&
            hidden.shape() == input.shape(),
            "Hidden States storage changed");

        check(
            ws.scratch.data() == scratchAddress,
            "Scratch storage changed");

        check(
            cache.key(0).data() == keyAddress &&
            cache.value(0).data() == valueAddress,
            "KV Cache storage changed");

        check(
            ws.qLinear.shape() ==
                std::vector<int64_t>{B, S, 896},

            "Q Linear shape not restored");

        check(
            ws.kLinear.shape() ==
                std::vector<int64_t>{B, S, 128} &&
            ws.vLinear.shape() ==
                std::vector<int64_t>{B, S, 128},

            "K/V Linear shape not restored");

        check(
            ws.qRope.shape() ==
                std::vector<int64_t>{B*S, 14, 64} &&
            ws.kRope.shape() ==
                std::vector<int64_t>{B*S, 2, 64},

            "RoPE shape not restored");

        check(
            ws.attention.shape() ==
                std::vector<int64_t>{B, 14, S, 64} &&
            ws.merged.shape() ==
                std::vector<int64_t>{B, S, 896},

            "Attention shape not restored");

        Tensor output = hidden.to(Device::cpu());

        checkFinite(output);

        check(
            std::memcmp(
                output.data(),
                input.data(),
                output.nbytes()) != 0,
            "Decoder Layer did not update hidden states");

        Tensor currentK =
            readCache(cache.key(0), newLength);

        Tensor currentV =
            readCache(cache.value(0), newLength);

        checkFinite(currentK);
        checkFinite(currentV);

        checkHistory(
            previousK, currentK,
            oldLength, newLength, B);

        checkHistory(
            previousV, currentV,
            oldLength, newLength, B);

        // 保存真实模型输出供 Python 对照
        if (manifest != nullptr) {

            const std::string prefix =
                name + "_" + std::to_string(step);

            writeTensor(
                dumpRoot / (prefix + "_input.bin"), input);

            writeTensor(
                dumpRoot / (prefix + "_output.bin"), output);

            writeTensor(
                dumpRoot / (prefix + "_k.bin"), currentK);

            writeTensor(
                dumpRoot / (prefix + "_v.bin"), currentV);

            *manifest
                << name << ' '
                << step << ' '
                << layerId << ' '
                << B << ' '
                << S << ' '
                << oldLength << '\n';
        }

        previousK = std::move(currentK);
        previousV = std::move(currentV);

        std::cout
            << "[PASS] " << name
            << " layer=" << layerId
            << " step=" << step
            << " B=" << B
            << " S=" << S
            << " cache_length=" << newLength
            << '\n';
    }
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

void testInvalid(
    const ModelConfig& config,
    const LayerWeights& weights,
    const CudaContext& context)
{
    KVCache cache(config, 1, 512, context);

    DecoderLayerWorkspace ws(
        config, 1, 1, 512, context);

    Tensor hidden(
        {1, 1, 896},
        DType::FP16,
        context.device());

    expectReject("Reject inactive cache step", [&] {

        decoderLayer(
            hidden, weights, config, cache,
            0, ws, true, context);
    });

    cache.beginStep(1);

    expectReject("Reject decode without history", [&] {

        decoderLayer(
            hidden, weights, config, cache,
            0, ws, false, context);
    });

    expectReject("Reject invalid layer index", [&] {

        decoderLayer(
            hidden, weights, config, cache,
            1, ws, true, context);
    });

    cache.abortStep();

    check(
        cache.seqLen() == 0 &&
        !cache.stepActive(),
        "Invalid test changed cache state");
}

} // namespace

int main(int argc, char** argv)
{
    try {
        CudaContext context(Device::cuda());

        const std::string mode =
            argc > 1 ? argv[1] : "--quick";

        if (mode == "--real") {

            check(argc == 5, "Invalid real model arguments");

            auto model = loadModelWeights(
                argv[2],
                argv[3],
                context.device());

            auto config = model.config;

            // 单层测试：Cache 只需要一层
            config.numHiddenLayers = 1;

            RopeTable rope(
                config, 512, context.device());

            const fs::path root = argv[4];

            fs::create_directories(root);

            std::ofstream manifest(root / "manifest.txt");

            check(static_cast<bool>(manifest),
                  "Cannot create manifest");

            writeTensor(
                root / "cos.bin",
                rope.cosTable().to(Device::cpu()));

            writeTensor(
                root / "sin.bin",
                rope.sinTable().to(Device::cpu()));

            runCase(
                "real_b1_s1", 0, 1, 1,
                config, model.layers.at(0),
                rope, context, root, &manifest);

            runCase(
                "real_b1_s37", 0, 1, 37,
                config, model.layers.at(0),
                rope, context, root, &manifest);

            runCase(
                "real_b2_s17", 0, 2, 17,
                config, model.layers.at(0),
                rope, context, root, &manifest);

            runCase(
                "real_b4_s37", 0, 4, 37,
                config, model.layers.at(0),
                rope, context, root, &manifest);

            runCase(
                "real_last_s256", 23, 1, 256,
                config, model.layers.at(23),
                rope, context, root, &manifest);
        }
        else {
            auto config = makeConfig();

            auto weights = makeWeights(context);

            RopeTable rope(
                config, 512, context.device());

            runCase(
                "synthetic_b1_s1", 0, 1, 1,
                config, weights, rope, context);

            runCase(
                "synthetic_b1_s37", 0, 1, 37,
                config, weights, rope, context);

            testInvalid(config, weights, context);

            if (mode == "--full") {
                runCase(
                    "synthetic_b2_s17", 0, 2, 17,
                    config, weights, rope, context);

                runCase(
                    "synthetic_b4_s37", 0, 4, 37,
                    config, weights, rope, context);

                runCase(
                    "synthetic_b1_s256", 0, 1, 256,
                    config, weights, rope, context);
            }
        }

        std::cout
            << "[PASS] All native Decoder Layer tests passed\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
