#include "minillm/decoder_layer_workspace.h"
#include "minillm/operators.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace minillm {

DecoderLayerWorkspace::DecoderLayerWorkspace(
    const ModelConfig& config,
    int64_t batchSize,
    int64_t seqLen,
    int64_t cacheCapacity,
    const CudaContext& context)
    : batchSize_(batchSize),
      seqLen_(seqLen),
      cacheCapacity_(cacheCapacity),
      device_(context.device()),
      stream_(context.stream())
{
    // 检查推理参数
    if (batchSize <= 0 ||
        seqLen <= 0 ||
        cacheCapacity < seqLen ||
        cacheCapacity > config.maxPositionEmbeddings ||
        cacheCapacity > std::numeric_limits<int>::max()) {

        throw std::invalid_argument(
            "Invalid Decoder Layer workspace dimensions");
    }

    const int64_t B = batchSize;
    const int64_t S = seqLen;

    const int64_t H = config.hiddenSize;
    const int64_t I = config.intermediateSize;

    const int64_t HQ = config.numAttentionHeads;
    const int64_t HKV = config.numKeyValueHeads;
    const int64_t D = config.headDim;

    // 检查模型结构
    if (H <= 0 ||
        I <= 0 ||
        HQ <= 0 ||
        HKV <= 0 ||
        D != 64 ||
        H % HQ != 0 ||
        H / HQ != D ||
        HQ % HKV != 0) {

        throw std::invalid_argument(
            "Invalid Decoder Layer model configuration");
    }

    if (B > std::numeric_limits<int64_t>::max() / S) {
        throw std::invalid_argument(
            "Decoder Layer token count overflow");
    }

    const int64_t M = B * S;
    const int64_t KV = HKV * D;

    // ========================================================
    // 1. 计算公共 Scratch Buffer 所需大小
    // ========================================================

    std::size_t scratchBytes = std::max({
        // Q / O Projection
        ops::linearWorkspaceBytes(M, H, H),

        // K / V Projection
        ops::linearWorkspaceBytes(M, KV, H),

        // Gate / Up Projection
        ops::linearWorkspaceBytes(M, I, H),

        // Down Projection
        ops::linearWorkspaceBytes(M, H, I)
    });

    // Decode 阶段的 KV Cache 有效长度会不断变化
    // 提前计算整个容量范围内所需的最大 Workspace
    if (S == 1) {
        for (int64_t length = 1;
             length <= cacheCapacity;
             ++length) {

            scratchBytes = std::max(
                scratchBytes,
                ops::decodeAttentionWorkspaceBytes(
                    B, HQ, HKV, length));
        }
    }

    // ========================================================
    // 2. 申请 RMSNorm 与 Q/K/V 投影空间
    // ========================================================

    norm = Tensor(
        {B, S, H}, DType::FP16, device_);

    qLinear = Tensor(
        {B, S, H}, DType::FP16, device_);

    kLinear = Tensor(
        {B, S, KV}, DType::FP16, device_);

    vLinear = Tensor(
        {B, S, KV}, DType::FP16, device_);

    // ========================================================
    // 3. 申请 RoPE 中间空间
    // ========================================================

    qRope = Tensor(
        {M, HQ, D}, DType::FP16, device_);

    kRope = Tensor(
        {M, HKV, D}, DType::FP16, device_);

    cos = Tensor(
        {M, D / 2}, DType::FP16, device_);

    sin = Tensor(
        {M, D / 2}, DType::FP16, device_);

    // ========================================================
    // 4. 申请 Attention 中间空间
    // ========================================================

    qHeads = Tensor(
        {B, HQ, S, D}, DType::FP16, device_);

    kHeads = Tensor(
        {B, HKV, S, D}, DType::FP16, device_);

    vHeads = Tensor(
        {B, HKV, S, D}, DType::FP16, device_);

    attention = Tensor(
        {B, HQ, S, D}, DType::FP16, device_);

    merged = Tensor(
        {B, S, H}, DType::FP16, device_);

    // ========================================================
    // 5. 申请 FFN 与输出投影空间
    // ========================================================

    gate = Tensor(
        {B, S, I}, DType::FP16, device_);

    up = Tensor(
        {B, S, I}, DType::FP16, device_);

    activated = Tensor(
        {B, S, I}, DType::FP16, device_);

    projected = Tensor(
        {B, S, H}, DType::FP16, device_);

    // ========================================================
    // 6. 申请公共临时显存
    // ========================================================

    scratch = Buffer(scratchBytes, device_);
}

int64_t DecoderLayerWorkspace::batchSize() const noexcept
{
    return batchSize_;
}

int64_t DecoderLayerWorkspace::seqLen() const noexcept
{
    return seqLen_;
}

int64_t DecoderLayerWorkspace::cacheCapacity() const noexcept
{
    return cacheCapacity_;
}

Device DecoderLayerWorkspace::device() const noexcept
{
    return device_;
}

cudaStream_t DecoderLayerWorkspace::stream() const noexcept
{
    return stream_;
}

std::size_t DecoderLayerWorkspace::allocatedBytes() const noexcept
{
    return
        norm.nbytes() +
        qLinear.nbytes() +
        kLinear.nbytes() +
        vLinear.nbytes() +
        qRope.nbytes() +
        kRope.nbytes() +
        qHeads.nbytes() +
        kHeads.nbytes() +
        vHeads.nbytes() +
        attention.nbytes() +
        merged.nbytes() +
        projected.nbytes() +
        gate.nbytes() +
        up.nbytes() +
        activated.nbytes() +
        cos.nbytes() +
        sin.nbytes() +
        scratch.bytes();
}

} // namespace minillm
