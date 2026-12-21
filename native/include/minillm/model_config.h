#pragma once

#include <cstdint>
#include <string>

namespace minillm {

// Qwen2 模型结构配置
struct ModelConfig {
    int64_t vocabSize = 0;
    int64_t hiddenSize = 0;
    int64_t intermediateSize = 0;

    int64_t numHiddenLayers = 0;
    int64_t numAttentionHeads = 0;
    int64_t numKeyValueHeads = 0;

    int64_t headDim = 0;
    int64_t groupSize = 0;

    int64_t maxPositionEmbeddings = 0;

    double rmsNormEps = 0.0;
    double ropeTheta = 0.0;

    int64_t bosTokenId = 0;
    int64_t eosTokenId = 0;

    bool tieWordEmbeddings = false;
};

// 从 JSON 文件读取模型配置
ModelConfig loadModelConfig(const std::string& path);

}  // namespace minillm
