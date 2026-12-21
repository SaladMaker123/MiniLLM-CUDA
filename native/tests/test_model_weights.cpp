#include "minillm/model_weights.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace minillm;

using Entry = std::pair<std::string, const Tensor*>;

void check(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::vector<Entry> collectWeights(
    const ModelWeights& weights,
    Device device)
{
    std::vector<Entry> entries;

    const auto& config = weights.config;

    const int64_t H = config.hiddenSize;
    const int64_t I = config.intermediateSize;
    const int64_t KV =
        config.numKeyValueHeads * config.headDim;

    auto add = [&](const std::string& name,
                   const Tensor& tensor,
                   const std::vector<int64_t>& shape)
    {
        check(tensor.shape() == shape,
              "Incorrect shape: " + name);

        check(tensor.dtype() == DType::FP16,
              "Incorrect dtype: " + name);

        check(tensor.device() == device,
              "Incorrect device: " + name);

        check(tensor.isContiguous(),
              "Non-contiguous tensor: " + name);

        check(tensor.data() != nullptr,
              "Null weight pointer: " + name);

        if (device.isCUDA()) {
            cudaPointerAttributes attr{};

            CUDA_CHECK(cudaPointerGetAttributes(
                &attr, tensor.data()));

            check(attr.type == cudaMemoryTypeDevice,
                  "Weight is not in GPU memory: " + name);

            check(attr.device == device.index(),
                  "Wrong CUDA device: " + name);
        }

        entries.emplace_back(name, &tensor);
    };

    add(
        "model.embed_tokens.weight",
        weights.embedTokens,
        {config.vocabSize, H});

    check(
        weights.layers.size() ==
            static_cast<std::size_t>(config.numHiddenLayers),
        "Incorrect layer count");

    for (std::size_t i = 0; i < weights.layers.size(); ++i) {
        const auto& layer = weights.layers[i];

        const std::string p =
            "model.layers." + std::to_string(i) + ".";

        add(p + "input_layernorm.weight",
            layer.inputLayerNorm, {H});

        add(p + "self_attn.q_proj.weight",
            layer.qWeight, {H, H});

        add(p + "self_attn.q_proj.bias",
            layer.qBias, {H});

        add(p + "self_attn.k_proj.weight",
            layer.kWeight, {KV, H});

        add(p + "self_attn.k_proj.bias",
            layer.kBias, {KV});

        add(p + "self_attn.v_proj.weight",
            layer.vWeight, {KV, H});

        add(p + "self_attn.v_proj.bias",
            layer.vBias, {KV});

        add(p + "self_attn.o_proj.weight",
            layer.oWeight, {H, H});

        add(p + "post_attention_layernorm.weight",
            layer.postAttentionLayerNorm, {H});

        add(p + "mlp.gate_proj.weight",
            layer.gateWeight, {I, H});

        add(p + "mlp.up_proj.weight",
            layer.upWeight, {I, H});

        add(p + "mlp.down_proj.weight",
            layer.downWeight, {H, I});
    }

    add("model.norm.weight", weights.finalNorm, {H});

    // 检查 LM Head 的权重共享关系
    if (config.tieWordEmbeddings) {
        check(
            weights.lmHead().data() ==
                weights.embedTokens.data(),
            "LM Head does not share embedding storage");

        check(
            weights.separateLmHead.empty(),
            "Unexpected separate LM Head allocation");
    }
    else {
        add(
            "lm_head.weight",
            weights.lmHead(),
            {config.vocabSize, H});

        check(
            weights.lmHead().data() !=
                weights.embedTokens.data(),
            "Unexpected weight sharing");
    }

    std::sort(
        entries.begin(),
        entries.end(),
        [](const Entry& a, const Entry& b) {
            return a.first < b.first;
        });

    return entries;
}

int main(int argc, char** argv)
{
    if (argc != 4) {
        std::cerr << "Usage: test_model_weights "
                     "<config> <weights> <mode>\n";
        return 1;
    }

    const std::string mode = argv[3];

    if (mode == "--expect-invalid") {
        try {
            auto weights = loadModelWeights(
                argv[1], argv[2], Device::cuda());
        }
        catch (const std::exception& e) {
            std::cout << "[PASS] Invalid model rejected: "
                      << e.what() << '\n';

            return 0;
        }

        std::cerr << "[FAIL] Invalid model accepted\n";
        return 1;
    }

    try {
        const Device device =
            mode == "--cpu-raw"
                ? Device::cpu()
                : Device::cuda();

        if (mode != "--raw" &&
            mode != "--cpu-raw" &&
            mode != "--check") {
            throw std::runtime_error("Unknown mode");
        }

        auto weights = loadModelWeights(
            argv[1], argv[2], device);

        const auto entries =
            collectWeights(weights, device);

        std::size_t totalBytes = 0;

        // 将权重逐个复制回 CPU
        for (const auto& entry : entries) {
            const Tensor& tensor = *entry.second;

            Tensor cpu = tensor.to(Device::cpu());

            totalBytes += cpu.nbytes();

            if (mode == "--raw" ||
                mode == "--cpu-raw") {
                std::cout.write(
                    static_cast<const char*>(cpu.data()),
                    static_cast<std::streamsize>(cpu.nbytes()));
            }
        }

        std::cerr
            << "[PASS] Model layers: "
            << weights.layers.size() << '\n'
            << "[PASS] Weight tensors: "
            << entries.size() << '\n'
            << "[PASS] Unique weight bytes: "
            << totalBytes << '\n'
            << "[PASS] Weight sharing validated\n"
            << "[PASS] All model weight metadata validated\n";

        return std::cout ? 0 : 1;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
