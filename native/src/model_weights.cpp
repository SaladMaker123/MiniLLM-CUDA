#include "minillm/model_weights.h"
#include "minillm/safetensors_reader.h"

#include <cuda_fp16.h>

#include <cstring>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace minillm {
namespace {

// 将 BF16 原始二进制数据转换为 FP32
float bf16ToFloat(uint16_t value)
{
    const uint32_t bits =
        static_cast<uint32_t>(value) << 16;

    float result;

    std::memcpy(&result, &bits, sizeof(result));

    return result;
}

// 将原始权重转换为 FP16
void convertToFP16(
    const Buffer& source,
    DType sourceDType,
    Tensor& destination)
{
    static_assert(sizeof(__half) == 2);

    const auto* src =
        static_cast<const unsigned char*>(source.data());

    auto* dst =
        static_cast<unsigned char*>(destination.data());

    const std::size_t count = destination.numel();

    if (sourceDType == DType::BF16) {
        for (std::size_t i = 0; i < count; ++i) {
            uint16_t bits;

            std::memcpy(
                &bits,
                src + i * sizeof(uint16_t),
                sizeof(uint16_t));

            const float value = bf16ToFloat(bits);

            const __half result = __float2half_rn(value);

            std::memcpy(
                dst + i * sizeof(__half),
                &result,
                sizeof(__half));
        }

        return;
    }

    if (sourceDType == DType::FP32) {
        for (std::size_t i = 0; i < count; ++i) {
            float value;

            std::memcpy(
                &value,
                src + i * sizeof(float),
                sizeof(float));

            const __half result = __float2half_rn(value);

            std::memcpy(
                dst + i * sizeof(__half),
                &result,
                sizeof(__half));
        }

        return;
    }

    throw std::runtime_error(
        "Unsupported weight conversion");
}

// 加载单个权重 Tensor
Tensor loadWeight(
    SafetensorsReader& reader,
    const std::string& name,
    const std::vector<int64_t>& expectedShape,
    Device device)
{
    // 1. 查询权重元数据
    const auto& metadata = reader.info(name);

    // 2. 检查实际权重形状
    if (metadata.shape != expectedShape) {
        throw std::runtime_error(
            "Weight shape mismatch: " + name);
    }

    // 3. 检查支持的数据类型
    if (metadata.dtype != DType::FP16 &&
        metadata.dtype != DType::BF16 &&
        metadata.dtype != DType::FP32) {
        throw std::runtime_error(
            "Unsupported weight dtype: " + name);
    }

    // 4. 申请 FP16 CPU Tensor
    Tensor cpuTensor(
        expectedShape,
        DType::FP16,
        Device::cpu());

    if (metadata.dtype == DType::FP16) {
        // 已经是 FP16，直接读取
        reader.readTensor(
            name,
            cpuTensor.data(),
            cpuTensor.nbytes());
    }
    else {
        // 读取原始权重至临时 CPU Buffer
        Buffer raw(
            metadata.byteSize,
            Device::cpu());

        reader.readTensor(
            name,
            raw.data(),
            raw.bytes());

        // 转换为 FP16
        convertToFP16(
            raw,
            metadata.dtype,
            cpuTensor);
    }

    // 5. CPU 目标直接返回，GPU 目标执行数据传输
    if (device.isCPU()) {
        return cpuTensor;
    }

    return cpuTensor.to(device);
}

// 加载单层 Transformer 的全部权重
LayerWeights loadLayerWeights(
    SafetensorsReader& reader,
    const ModelConfig& config,
    int64_t layerIndex,
    Device device)
{
    const std::string prefix =
        "model.layers." +
        std::to_string(layerIndex) + ".";

    const int64_t hidden = config.hiddenSize;

    const int64_t intermediate =
        config.intermediateSize;

    const int64_t kvDim =
        config.numKeyValueHeads * config.headDim;

    LayerWeights layer;

    // Attention 前的 RMSNorm
    layer.inputLayerNorm = loadWeight(
        reader,
        prefix + "input_layernorm.weight",
        {hidden},
        device);

    // Q 线性投影
    layer.qWeight = loadWeight(
        reader,
        prefix + "self_attn.q_proj.weight",
        {hidden, hidden},
        device);

    layer.qBias = loadWeight(
        reader,
        prefix + "self_attn.q_proj.bias",
        {hidden},
        device);

    // K 线性投影
    layer.kWeight = loadWeight(
        reader,
        prefix + "self_attn.k_proj.weight",
        {kvDim, hidden},
        device);

    layer.kBias = loadWeight(
        reader,
        prefix + "self_attn.k_proj.bias",
        {kvDim},
        device);

    // V 线性投影
    layer.vWeight = loadWeight(
        reader,
        prefix + "self_attn.v_proj.weight",
        {kvDim, hidden},
        device);

    layer.vBias = loadWeight(
        reader,
        prefix + "self_attn.v_proj.bias",
        {kvDim},
        device);

    // Attention 输出投影
    layer.oWeight = loadWeight(
        reader,
        prefix + "self_attn.o_proj.weight",
        {hidden, hidden},
        device);

    // MLP 前的 RMSNorm
    layer.postAttentionLayerNorm = loadWeight(
        reader,
        prefix + "post_attention_layernorm.weight",
        {hidden},
        device);

    // MLP Gate 投影
    layer.gateWeight = loadWeight(
        reader,
        prefix + "mlp.gate_proj.weight",
        {intermediate, hidden},
        device);

    // MLP Up 投影
    layer.upWeight = loadWeight(
        reader,
        prefix + "mlp.up_proj.weight",
        {intermediate, hidden},
        device);

    // MLP Down 投影
    layer.downWeight = loadWeight(
        reader,
        prefix + "mlp.down_proj.weight",
        {hidden, intermediate},
        device);

    return layer;
}

}  // namespace

ModelWeights loadModelWeights(
    const std::string& configPath,
    const std::string& weightsPath,
    Device device)
{
    ModelWeights weights;

    // 1. 加载模型配置
    weights.config = loadModelConfig(configPath);

    const ModelConfig& config = weights.config;

    // 2. 打开模型权重文件
    SafetensorsReader reader(weightsPath);

    // 检查权重数量
    if (static_cast<uint64_t>(config.numHiddenLayers) >
        (std::numeric_limits<std::size_t>::max() - 3) / 12) {
        throw std::runtime_error("Layer count overflow");
    }

    const std::size_t expectedCount =
        static_cast<std::size_t>(config.numHiddenLayers) * 12
        + 2
        + (config.tieWordEmbeddings ? 0 : 1);

    if (reader.numTensors() != expectedCount) {
        throw std::runtime_error(
            "Unexpected model weight count");
    }

    // 3. 加载 Embedding 权重
    weights.embedTokens = loadWeight(
        reader,
        "model.embed_tokens.weight",
        {config.vocabSize, config.hiddenSize},
        device);

    // 4. 依次加载所有 Transformer Layer
    weights.layers.reserve(
        static_cast<std::size_t>(config.numHiddenLayers));

    for (int64_t i = 0; i < config.numHiddenLayers; ++i) {
        weights.layers.push_back(
            loadLayerWeights(
                reader,
                config,
                i,
                device));
    }

    // 5. 加载最终 RMSNorm 权重
    weights.finalNorm = loadWeight(
        reader,
        "model.norm.weight",
        {config.hiddenSize},
        device);

    // 6. 仅在不共享权重时单独加载 LM Head
    if (!config.tieWordEmbeddings) {
        weights.separateLmHead = loadWeight(
            reader,
            "lm_head.weight",
            {config.vocabSize, config.hiddenSize},
            device);
    }

    return weights;
}

}  // namespace minillm
