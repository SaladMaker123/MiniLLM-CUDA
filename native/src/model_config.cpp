#include "minillm/model_config.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace minillm {
namespace {

using Json = nlohmann::json;

// 读取整数参数，并检查类型和范围
int64_t readInt(const Json& j, const char* key)
{
    const auto& value = j.at(key);

    if (!value.is_number_integer()) {
        throw std::runtime_error(
            std::string("Expected integer: ") + key);
    }

    if (value.is_number_unsigned() &&
        value.get<uint64_t>() >
            static_cast<uint64_t>(
                std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error(
            std::string("Integer overflow: ") + key);
    }

    return value.get<int64_t>();
}

// 读取必须为正数的整数参数
int64_t readPositiveInt(const Json& j, const char* key)
{
    const int64_t value = readInt(j, key);

    if (value <= 0) {
        throw std::runtime_error(
            std::string("Expected positive integer: ") + key);
    }

    return value;
}

// 读取必须为正数的浮点参数
double readPositiveNumber(const Json& j, const char* key)
{
    const auto& field = j.at(key);

    if (!field.is_number()) {
        throw std::runtime_error(
            std::string("Expected number: ") + key);
    }

    const double value = field.get<double>();

    if (!std::isfinite(value) || value <= 0.0) {
        throw std::runtime_error(
            std::string("Invalid positive number: ") + key);
    }

    return value;
}

}  // namespace

ModelConfig loadModelConfig(const std::string& path)
{
    // 1. 打开并解析 JSON 文件
    std::ifstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Cannot open model config: " + path);
    }

    Json j;
    file >> j;

    // 2. 检查模型架构
    if (j.at("model_type").get<std::string>() != "qwen2") {
        throw std::runtime_error(
            "Only Qwen2 architecture is supported");
    }

    if (j.at("hidden_act").get<std::string>() != "silu") {
        throw std::runtime_error(
            "Only SiLU activation is supported");
    }

    if (j.value("use_sliding_window", false)) {
        throw std::runtime_error(
            "Sliding window attention is not supported");
    }

    if (j.contains("rope_scaling") &&
        !j.at("rope_scaling").is_null()) {
        throw std::runtime_error(
            "RoPE scaling is not supported");
    }

    ModelConfig config;

    // 3. 读取模型结构参数
    config.vocabSize =
        readPositiveInt(j, "vocab_size");

    config.hiddenSize =
        readPositiveInt(j, "hidden_size");

    config.intermediateSize =
        readPositiveInt(j, "intermediate_size");

    config.numHiddenLayers =
        readPositiveInt(j, "num_hidden_layers");

    config.numAttentionHeads =
        readPositiveInt(j, "num_attention_heads");

    config.numKeyValueHeads =
        readPositiveInt(j, "num_key_value_heads");

    config.maxPositionEmbeddings =
        readPositiveInt(j, "max_position_embeddings");

    config.rmsNormEps =
        readPositiveNumber(j, "rms_norm_eps");

    config.ropeTheta =
        readPositiveNumber(j, "rope_theta");

    config.bosTokenId =
        readInt(j, "bos_token_id");

    config.eosTokenId =
        readInt(j, "eos_token_id");

    config.tieWordEmbeddings =
        j.at("tie_word_embeddings").get<bool>();

    // 4. 检查 Head 之间的维度关系
    if (config.hiddenSize % config.numAttentionHeads != 0) {
        throw std::runtime_error(
            "Hidden size is not divisible by attention heads");
    }

    if (config.numAttentionHeads %
        config.numKeyValueHeads != 0) {
        throw std::runtime_error(
            "Invalid GQA head configuration");
    }

    // 5. 计算派生参数
    config.headDim =
        config.hiddenSize / config.numAttentionHeads;

    config.groupSize =
        config.numAttentionHeads / config.numKeyValueHeads;

    if (j.contains("head_dim") &&
        readPositiveInt(j, "head_dim") != config.headDim) {
        throw std::runtime_error(
            "Inconsistent head dimension");
    }

    // 当前自研 Attention 算子仅支持 HeadDim=64
    if (config.headDim != 64) {
        throw std::runtime_error(
            "Only head dimension 64 is supported");
    }

    // 6. 检查特殊 Token 的编号
    if (config.bosTokenId < 0 ||
        config.bosTokenId >= config.vocabSize ||
        config.eosTokenId < 0 ||
        config.eosTokenId >= config.vocabSize) {
        throw std::runtime_error(
            "Invalid special token ID");
    }

    return config;
}

}  // namespace minillm
