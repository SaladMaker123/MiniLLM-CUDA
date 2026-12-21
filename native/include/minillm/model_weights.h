#pragma once

#include "minillm/model_config.h"
#include "minillm/tensor.h"

#include <string>
#include <vector>

namespace minillm {

// 单层 Transformer 的权重
struct LayerWeights {
    Tensor inputLayerNorm;

    Tensor qWeight;
    Tensor qBias;

    Tensor kWeight;
    Tensor kBias;

    Tensor vWeight;
    Tensor vBias;

    Tensor oWeight;

    Tensor postAttentionLayerNorm;

    Tensor gateWeight;
    Tensor upWeight;
    Tensor downWeight;
};

// 完整模型的权重
struct ModelWeights {
    ModelConfig config;

    Tensor embedTokens;

    std::vector<LayerWeights> layers;

    Tensor finalNorm;

    // 仅在 Embedding 和 LM Head 不共享时使用
    Tensor separateLmHead;

    // 获取实际使用的 LM Head 权重
    const Tensor& lmHead() const noexcept
    {
        if (config.tieWordEmbeddings) {
            return embedTokens;
        }

        return separateLmHead;
    }
};

// 加载完整模型权重
ModelWeights loadModelWeights(
    const std::string& configPath,
    const std::string& weightsPath,
    Device device = Device::cuda());

}  // namespace minillm
