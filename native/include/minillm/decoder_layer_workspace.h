#pragma once

#include "minillm/model_config.h"
#include "minillm/tensor.h"
#include "minillm/cuda_context.h"

namespace minillm {

class DecoderLayerWorkspace {
public:
    DecoderLayerWorkspace(
        const ModelConfig& config,
        int64_t batchSize,
        int64_t seqLen,
        int64_t cacheCapacity,
        const CudaContext& context);

    DecoderLayerWorkspace(
        const DecoderLayerWorkspace&) = delete;

    DecoderLayerWorkspace& operator=(
        const DecoderLayerWorkspace&) = delete;

    int64_t batchSize() const noexcept;
    int64_t seqLen() const noexcept;
    int64_t cacheCapacity() const noexcept;

    Device device() const noexcept;
    cudaStream_t stream() const noexcept;

    std::size_t allocatedBytes() const noexcept;

    // RMSNorm 中间输出
    Tensor norm;

    // Q/K/V 线性投影
    Tensor qLinear;
    Tensor kLinear;
    Tensor vLinear;

    // RoPE 输出
    Tensor qRope;
    Tensor kRope;

    // BHSD 布局
    Tensor qHeads;
    Tensor kHeads;
    Tensor vHeads;

    // Attention 中间结果
    Tensor attention;
    Tensor merged;

    // O Projection 与 Down Projection 共享
    Tensor projected;

    // FFN 中间结果
    Tensor gate;
    Tensor up;
    Tensor activated;

    // 当前推理步骤使用的 RoPE 参数
    Tensor cos;
    Tensor sin;

    // GEMM 与 Decode Attention 共用的临时空间
    Buffer scratch;

private:
    int64_t batchSize_;
    int64_t seqLen_;
    int64_t cacheCapacity_;

    Device device_;
    cudaStream_t stream_;
};

} // namespace minillm
