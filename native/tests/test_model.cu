#include "minillm/model.h"

#include <cuda_fp16.h>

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

Tensor makeWeight(
    const std::vector<int64_t>& shape,
    uint32_t seed,
    float scale,
    float offset = 0.0f)
{
    Tensor cpu(shape, DType::FP16);

    auto* data = static_cast<__half*>(cpu.data());

    for (std::size_t i = 0; i < cpu.numel(); ++i) {
        seed = seed * 1664525u + 1013904223u;

        int value =
            static_cast<int>((seed >> 16) % 17) - 8;

        data[i] = __float2half_rn(
            offset + value * scale);
    }

    return cpu.to(Device::cuda());
}

// 构造小型模型，降低 Sanitizer 测试开销
ModelWeights makeSyntheticWeights()
{
    ModelWeights w;
    auto& c = w.config;

    c.vocabSize = 257;
    c.hiddenSize = 128;
    c.intermediateSize = 256;

    c.numHiddenLayers = 3;
    c.numAttentionHeads = 2;
    c.numKeyValueHeads = 1;

    c.headDim = 64;
    c.groupSize = 2;

    c.maxPositionEmbeddings = 64;
    c.rmsNormEps = 1e-6;
    c.ropeTheta = 1000000.0;
    c.tieWordEmbeddings = true;

    uint32_t seed = 100;

    auto make = [&](std::vector<int64_t> shape,
                    float scale = 1.0f / 128,
                    float offset = 0.0f) {

        return makeWeight(
            shape, ++seed, scale, offset);
    };

    w.embedTokens = make(
        {257, 128}, 1.0f / 32);

    w.finalNorm = make(
        {128}, 0.01f, 1.0f);

    for (int i = 0; i < 3; ++i) {
        LayerWeights layer;

        layer.inputLayerNorm =
            make({128}, 0.01f, 1.0f);

        layer.qWeight = make({128, 128});
        layer.qBias = make({128});

        layer.kWeight = make({64, 128});
        layer.kBias = make({64});

        layer.vWeight = make({64, 128});
        layer.vBias = make({64});

        layer.oWeight = make({128, 128});

        layer.postAttentionLayerNorm =
            make({128}, 0.01f, 1.0f);

        layer.gateWeight = make({256, 128});
        layer.upWeight = make({256, 128});
        layer.downWeight = make({128, 256});

        w.layers.push_back(std::move(layer));
    }

    return w;
}

Tensor makeIds(
    int64_t B,
    int64_t S,
    int64_t vocab,
    uint32_t seed)
{
    Tensor cpu({B, S}, DType::INT64);

    auto* data = static_cast<int64_t*>(cpu.data());

    for (std::size_t i = 0; i < cpu.numel(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        data[i] = seed % vocab;
    }

    return cpu;
}

void checkFinite(const Tensor& cpu)
{
    const auto* data =
        static_cast<const __half*>(cpu.data());

    for (std::size_t i = 0; i < cpu.numel(); ++i) {
        check(
            std::isfinite(__half2float(data[i])),
            "Non-finite model logits");
    }
}

void writeTensor(
    const fs::path& path,
    const Tensor& cpu)
{
    std::ofstream file(path, std::ios::binary);

    check(static_cast<bool>(file),
          "Cannot create output file");

    file.write(
        static_cast<const char*>(cpu.data()),
        static_cast<std::streamsize>(cpu.nbytes()));

    check(static_cast<bool>(file),
          "Cannot write output file");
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

void runCase(
    const NativeModel& model,
    const std::string& name,
    int64_t B,
    int64_t S,
    const fs::path& root = {},
    std::ostream* manifest = nullptr)
{
    const auto& config = model.config();
    const auto& ctx = model.context();

    InferenceSession session(model, B, S);

    const auto initialBytes =
        session.allocatedBytes();

    std::vector<const void*> keyAddresses;
    std::vector<const void*> valueAddresses;

    for (int64_t layer = 0;
         layer < config.numHiddenLayers;
         ++layer) {

        keyAddresses.push_back(
            session.cache().key(layer).data());

        valueAddresses.push_back(
            session.cache().value(layer).data());
    }

    const void* logitsAddress = nullptr;

    Tensor firstLogits;

    // Prefill + 两轮 Decode
    for (int step = 0; step < 3; ++step) {
        const int64_t count =
            step == 0 ? S : 1;

        Tensor input = makeIds(
            B,
            count,
            config.vocabSize,
            12345 + step * 100);

        Tensor gpu = input.to(ctx.device());

        const Tensor& output =
            step == 0
            ? session.prefill(gpu)
            : session.decode(gpu);

        ctx.synchronize();

        check(
            output.shape() ==
                std::vector<int64_t>{
                    B, 1, config.vocabSize},
            "Incorrect logits shape");

        check(
            session.seqLen() == S + step,
            "Incorrect global sequence length");

        check(
            !session.cache().stepActive(),
            "KV Cache step not committed");

        for (int64_t layer = 0;
             layer < config.numHiddenLayers;
             ++layer) {

            check(
                session.cache().layerLength(layer) ==
                    S + step,
                "Incorrect layer sequence length");

            check(
                session.cache().key(layer).data() ==
                    keyAddresses[layer],
                "K Cache storage changed");

            check(
                session.cache().value(layer).data() ==
                    valueAddresses[layer],
                "V Cache storage changed");
        }

        check(
            session.allocatedBytes() == initialBytes,
            "Session allocation size changed");

        if (step == 0) {
            logitsAddress = output.data();
        }
        else {
            check(
                output.data() == logitsAddress,
                "Logits storage changed");
        }

        Tensor cpu = output.to(Device::cpu());

        checkFinite(cpu);

        if (manifest != nullptr) {
            std::string prefix =
                name + "_" + std::to_string(step);

            writeTensor(
                root / (prefix + "_ids.bin"),
                input);

            writeTensor(
                root / (prefix + "_logits.bin"),
                cpu);

            *manifest
                << name << ' '
                << step << ' '
                << B << ' '
                << count << '\n';
        }

        if (step == 0) {
            firstLogits = std::move(cpu);
        }

        std::cout
            << "[PASS] " << name
            << " step=" << step
            << " B=" << B
            << " S=" << count
            << " cache_length=" << session.seqLen()
            << " session_bytes=" << initialBytes
            << '\n';
    }

    // 已达到容量时拒绝进一步 Decode
    if (session.seqLen() == session.capacity()) {

        Tensor ids = makeIds(
            B, 1, config.vocabSize, 321
        ).to(ctx.device());

        expectReject(
            "Reject decode beyond capacity", [&] {

            session.decode(ids);
        });
    }

    // 重置后重新执行相同的 Prompt
    session.reset();

    check(session.seqLen() == 0,
          "Session reset failed");

    Tensor repeat = makeIds(
        B, S, config.vocabSize, 12345
    ).to(ctx.device());

    const Tensor& result = session.prefill(repeat);

    ctx.synchronize();

    Tensor repeated = result.to(Device::cpu());

    check(
        std::memcmp(
            repeated.data(),
            firstLogits.data(),
            repeated.nbytes()) == 0,
        "Reset and repeated prefill mismatch");

    check(
        result.data() == logitsAddress,
        "Logits storage changed after reset");

    std::cout
        << "[PASS] " << name
        << " reset and reuse"
        << '\n';
}

void testInvalid(const NativeModel& model)
{
    const auto device = model.context().device();

    InferenceSession session(model, 1, 7);

    Tensor ids = makeIds(
        1, 1, model.config().vocabSize, 999
    ).to(device);

    Tensor prompt = makeIds(
        1, 7, model.config().vocabSize, 123
    ).to(device);

    Tensor wrongType(
        {1, 7}, DType::FP16, device);

    expectReject("Reject decode without prefill", [&] {
        session.decode(ids);
    });

    expectReject("Reject incorrect input shape", [&] {
        session.prefill(ids);
    });

    expectReject("Reject incorrect input dtype", [&] {
        session.prefill(wrongType);
    });

    session.prefill(prompt);

    expectReject("Reject repeated prefill", [&] {
        session.prefill(prompt);
    });

    model.context().synchronize();

    expectReject("Reject zero batch", [&] {
        InferenceSession invalid(model, 0, 7);
    });

    expectReject("Reject excessive prompt length", [&] {
        InferenceSession invalid(
            model, 1, model.capacity() + 1);
    });
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const std::string mode =
            argc > 1 ? argv[1] : "--quick";

        if (mode == "--real") {
            check(argc == 4,
                  "Invalid real model arguments");

            const fs::path modelDir = argv[2];
            const fs::path root = argv[3];

            fs::create_directories(root);

            std::ofstream manifest(
                root / "manifest.txt");

            check(static_cast<bool>(manifest),
                  "Cannot create manifest");

            NativeModel model(
                (modelDir / "config.json").string(),
                (modelDir / "model.safetensors").string(),
                512);

            check(
                model.config().numHiddenLayers == 24,
                "Expected 24-layer Qwen model");

            runCase(
                model, "real_b1_s1", 1, 1,
                root, &manifest);

            runCase(
                model, "real_b1_s37", 1, 37,
                root, &manifest);

            runCase(
                model, "real_b1_s256", 1, 256,
                root, &manifest);

            runCase(
                model, "real_b2_s17", 2, 17,
                root, &manifest);

            runCase(
                model, "real_b4_s37", 4, 37,
                root, &manifest);
        }
        else {
            NativeModel model(
                makeSyntheticWeights(), 64);

            runCase(model, "small_b1_s7", 1, 7);

            testInvalid(model);

            if (mode == "--full") {
                runCase(model, "small_b2_s17", 2, 17);

                runCase(model, "small_b4_s7", 4, 7);

                // Prefill 62 + Decode 2，恰好达到容量
                runCase(
                    model, "small_capacity", 1, 62);
            }
        }

        std::cout
            << "[PASS] All native model tests passed\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
