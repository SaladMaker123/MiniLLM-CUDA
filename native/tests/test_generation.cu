#include "minillm/generation.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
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

Tensor constant(
    const std::vector<int64_t>& shape,
    float value)
{
    Tensor cpu(shape, DType::FP16);

    auto* data = static_cast<__half*>(cpu.data());

    for (std::size_t i = 0; i < cpu.numel(); ++i) {
        data[i] = __float2half_rn(value);
    }

    return cpu.to(Device::cuda());
}

// 构造输出完全可预测的测试模型
ModelWeights makeSyntheticWeights()
{
    ModelWeights w;

    auto& c = w.config;

    c.vocabSize = 8;
    c.hiddenSize = 128;
    c.intermediateSize = 32;

    c.numHiddenLayers = 2;
    c.numAttentionHeads = 2;
    c.numKeyValueHeads = 1;

    c.headDim = 64;
    c.groupSize = 2;

    c.maxPositionEmbeddings = 8;
    c.rmsNormEps = 1e-6;
    c.ropeTheta = 1000000.0;

    c.tieWordEmbeddings = false;

    // Embedding 使用 One-hot 向量
    Tensor embed({8, 128}, DType::FP16);

    std::memset(
        embed.data(), 0, embed.nbytes());

    auto* e = static_cast<__half*>(embed.data());

    for (int i = 0; i < 8; ++i) {
        e[i * 128 + i] = __float2half_rn(1.0f);
    }

    w.embedTokens = embed.to(Device::cuda());

    // Transformer 权重置零
    // Residual Add 使 Hidden States 保持不变
    for (int i = 0; i < 2; ++i) {
        LayerWeights layer;

        layer.inputLayerNorm =
            constant({128}, 1);

        layer.qWeight = constant({128, 128}, 0);
        layer.qBias = constant({128}, 0);

        layer.kWeight = constant({64, 128}, 0);
        layer.kBias = constant({64}, 0);

        layer.vWeight = constant({64, 128}, 0);
        layer.vBias = constant({64}, 0);

        layer.oWeight = constant({128, 128}, 0);

        layer.postAttentionLayerNorm =
            constant({128}, 1);

        layer.gateWeight = constant({32, 128}, 0);
        layer.upWeight = constant({32, 128}, 0);
        layer.downWeight = constant({128, 32}, 0);

        w.layers.push_back(std::move(layer));
    }

    w.finalNorm = constant({128}, 1);

    // 人为规定 Token 之间的生成关系
    //
    // 0 -> 1 -> 2 -> 3 -> 4 -> 4
    // 5 -> 6 -> 7 -> 7

    const int transitions[] = {
        1, 2, 3, 4, 4, 6, 7, 7
    };

    Tensor head({8, 128}, DType::FP16);

    std::memset(
        head.data(), 0, head.nbytes());

    auto* h = static_cast<__half*>(head.data());

    for (int i = 0; i < 8; ++i) {
        h[transitions[i] * 128 + i] =
            __float2half_rn(1.0f);
    }

    w.separateLmHead = head.to(Device::cuda());

    return w;
}

Tensor makeIds(
    int64_t B,
    int64_t S,
    const std::vector<int64_t>& values)
{
    Tensor ids({B, S}, DType::INT64);

    check(ids.numel() == values.size(),
          "Incorrect test ID count");

    if (!values.empty()) {
        std::memcpy(
            ids.data(),
            values.data(),
            ids.nbytes());
    }

    return ids;
}

void compareIds(
    const Tensor& actual,
    const std::vector<int64_t>& shape,
    const std::vector<int64_t>& expected)
{
    check(
        actual.shape() == shape,
        "Generation shape mismatch");

    check(
        actual.dtype() == DType::INT64 &&
        actual.device().isCPU(),
        "Incorrect generation output tensor");

    check(
        actual.numel() == expected.size(),
        "Incorrect generation output length");

    if (!expected.empty()) {
        check(
            std::memcmp(
                actual.data(),
                expected.data(),
                actual.nbytes()) == 0,
            "Generated token mismatch");
    }
}

void runCase(
    const NativeModel& model,
    const char* name,
    int64_t B,
    int64_t S,
    const std::vector<int64_t>& input,
    GenerationOptions options,
    int64_t expectedLength,
    const std::vector<int64_t>& expected)
{
    GreedyGenerator generator(
        model, B, S, std::move(options));

    Tensor ids = makeIds(B, S, input);

    const auto bytes = generator.allocatedBytes();

    // 重复执行，验证缓存及 Workspace 可复用
    for (int repeat = 0; repeat < 2; ++repeat) {

        GenerationTiming timing;

        Tensor output = generator.generate(
            ids,
            repeat == 1 ? &timing : nullptr);

        if (repeat == 1) {
            if (expectedLength == 0) {
                check(
                    timing.ttftMs == 0.0 &&
                    timing.totalMs == 0.0,
                    "Invalid empty generation timing");
            }
            else {
                check(
                    timing.ttftMs > 0.0 &&
                    timing.totalMs >= timing.ttftMs,
                    "Invalid generation timing");
            }
        }

        compareIds(
            output,
            {B, expectedLength},
            expected);

        const int64_t expectedCacheLength =
            expectedLength == 0
            ? 0
            : S + expectedLength - 1;

        check(
            generator.seqLen() == expectedCacheLength,
            "Incorrect generation cache length");

        check(
            generator.allocatedBytes() == bytes,
            "Generation allocation size changed");
    }

    std::cout
        << "[PASS] " << name
        << " B=" << B
        << " S=" << S
        << " generated=" << expectedLength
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

void testInvalid(const NativeModel& model)
{
    expectReject("Reject negative maxNewTokens", [&] {
        GreedyGenerator g(model, 1, 2, {-1, {}, 0});
    });

    expectReject("Reject invalid EOS", [&] {
        GreedyGenerator g(model, 1, 2, {4, {8}, 0});
    });

    expectReject("Reject invalid Padding", [&] {
        GreedyGenerator g(model, 1, 2, {4, {}, 8});
    });

    expectReject("Reject generation beyond capacity", [&] {
        GreedyGenerator g(model, 1, 2, {8, {}, 0});
    });

    GreedyGenerator g(model, 1, 2, {4, {}, 0});

    Tensor negative = makeIds(1, 2, {0, -1});
    Tensor excessive = makeIds(1, 2, {0, 8});
    Tensor wrongShape = makeIds(1, 1, {1});

    expectReject("Reject negative Token ID", [&] {
        g.generate(negative);
    });

    expectReject("Reject excessive Token ID", [&] {
        g.generate(excessive);
    });

    expectReject("Reject incorrect input shape", [&] {
        g.generate(wrongShape);
    });

    Tensor wrongType({1, 2}, DType::FP16);

    expectReject("Reject incorrect input dtype", [&] {
        g.generate(wrongType);
    });

    Tensor gpu = makeIds(1, 2, {0, 1})
        .to(Device::cuda());

    expectReject("Reject GPU input at generation boundary", [&] {
        g.generate(gpu);
    });
}

// 使用模型前向接口和 CPU Argmax 构造独立参考循环
Tensor manualGenerate(
    const NativeModel& model,
    const Tensor& input,
    int64_t T)
{
    const int64_t B = input.shape()[0];
    const int64_t S = input.shape()[1];
    const int64_t V = model.config().vocabSize;

    const auto& ctx = model.context();

    InferenceSession session(model, B, S);

    Tensor gpu = input.to(ctx.device());

    const Tensor* logits = &session.prefill(gpu);

    Tensor result({B, T}, DType::INT64);

    auto* out = static_cast<int64_t*>(result.data());

    for (int64_t step = 0; step < T; ++step) {

        ctx.synchronize();

        Tensor cpu = logits->to(Device::cpu());

        const auto* data =
            static_cast<const __half*>(cpu.data());

        Tensor next({B, 1}, DType::INT64);

        auto* nextPtr =
            static_cast<int64_t*>(next.data());

        for (int64_t b = 0; b < B; ++b) {
            int64_t best = 0;

            float bestValue =
                __half2float(data[b * V]);

            for (int64_t v = 1; v < V; ++v) {
                const float value =
                    __half2float(data[b * V + v]);

                check(
                    std::isfinite(value),
                    "Non-finite reference logits");

                if (value > bestValue) {
                    best = v;
                    bestValue = value;
                }
            }

            nextPtr[b] = best;
            out[b * T + step] = best;
        }

        if (step + 1 < T) {
            Tensor nextGpu = next.to(ctx.device());

            logits = &session.decode(nextGpu);

            ctx.synchronize();
        }
    }

    return result;
}

void runReal(
    const NativeModel& model,
    const fs::path& root)
{
    std::ifstream manifest(root / "manifest.txt");

    check(static_cast<bool>(manifest),
          "Cannot open generation manifest");

    std::string name;

    int64_t B, S, T;

    while (manifest >> name >> B >> S >> T) {

        Tensor input({B, S}, DType::INT64);

        std::ifstream file(
            root / (name + "_input.bin"),
            std::ios::binary);

        check(static_cast<bool>(file),
              "Cannot open input fixture");

        file.read(
            static_cast<char*>(input.data()),
            static_cast<std::streamsize>(
                input.nbytes()));

        check(static_cast<bool>(file),
              "Cannot read input fixture");

        GreedyGenerator generator(
            model, B, S, {T, {}, 0});

        Tensor result = generator.generate(input);

        Tensor reference =
            manualGenerate(model, input, T);

        check(
            result.shape() == reference.shape(),
            "Real generation shape mismatch");

        check(
            std::memcmp(
                result.data(),
                reference.data(),
                result.nbytes()) == 0,
            "Real native generation loop mismatch");

        std::ofstream out(
            root / (name + "_output.bin"),
            std::ios::binary);

        out.write(
            static_cast<const char*>(result.data()),
            static_cast<std::streamsize>(
                result.nbytes()));

        check(static_cast<bool>(out),
              "Cannot write generation output");

        std::cout
            << "[PASS] Real generation"
            << " " << name
            << " B=" << B
            << " S=" << S
            << " generated=" << T
            << " native_loop_match=100%"
            << '\n';
    }
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const std::string mode =
            argc > 1 ? argv[1] : "--quick";

        if (mode == "--real") {
            check(argc == 4, "Invalid real arguments");

            const fs::path modelDir = argv[2];

            NativeModel model(
                (modelDir / "config.json").string(),
                (modelDir / "model.safetensors").string(),
                512);

            runReal(model, argv[3]);
        }
        else {
            NativeModel model(
                makeSyntheticWeights(), 8);

            runCase(
                model, "Greedy without EOS",
                1, 2, {0, 1},
                {4, {}, 0},
                4, {2, 3, 4, 4});

            runCase(
                model, "EOS early stopping",
                1, 2, {0, 1},
                {5, {4}, 0},
                3, {2, 3, 4});

            runCase(
                model, "Batch EOS and padding",
                2, 1, {3, 1},
                {5, {4}, 0},
                3, {4, 0, 0, 2, 3, 4});

            testInvalid(model);

            if (mode == "--full") {

                runCase(
                    model, "Multiple EOS IDs",
                    2, 1, {3, 6},
                    {5, {4, 7}, 0},
                    1, {4, 7});

                runCase(
                    model, "Default EOS padding",
                    2, 1, {3, 1},
                    {5, {4}, -1},
                    3, {4, 4, 4, 2, 3, 4});

                runCase(
                    model, "Zero generated tokens",
                    1, 2, {0, 1},
                    {0, {}, 0},
                    0, {});

                runCase(
                    model, "Exact cache capacity",
                    1, 2, {0, 1},
                    {7, {}, 0},
                    7, {2, 3, 4, 4, 4, 4, 4});
            }
        }

        std::cout
            << "[PASS] All native generation tests passed\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
