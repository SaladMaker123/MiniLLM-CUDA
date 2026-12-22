#pragma once

#include "minillm/decoder_layer.h"
#include "minillm/rope_table.h"

#include <string>

namespace minillm {

// 模型的共享资源
class NativeModel {
public:
    NativeModel(
        ModelWeights weights,
        int64_t maxSeqLen);

    NativeModel(
        const std::string& configPath,
        const std::string& weightsPath,
        int64_t maxSeqLen,
        Device device = Device::cuda());

    NativeModel(const NativeModel&) = delete;
    NativeModel& operator=(const NativeModel&) = delete;

    const ModelConfig& config() const noexcept;
    const ModelWeights& weights() const noexcept;
    const RopeTable& rope() const noexcept;
    const CudaContext& context() const noexcept;

    int64_t capacity() const noexcept;

private:
    CudaContext context_;
    ModelWeights weights_;
    RopeTable rope_;
};

// 单次推理请求的独立资源
class InferenceSession {
public:
    InferenceSession(
        const NativeModel& model,
        int64_t batchSize,
        int64_t promptLength);

    InferenceSession(const InferenceSession&) = delete;

    InferenceSession& operator=(
        const InferenceSession&) = delete;

    // 输入 GPU INT64 [B,S]
    // 输出 GPU FP16 [B,1,Vocab]
    const Tensor& prefill(const Tensor& inputIds);

    // 输入 GPU INT64 [B,1]
    const Tensor& decode(const Tensor& inputIds);

    // 清空有效缓存长度，保留已经申请的显存
    void reset() noexcept;

    int64_t batchSize() const noexcept;
    int64_t promptLength() const noexcept;
    int64_t capacity() const noexcept;
    int64_t seqLen() const noexcept;

    std::size_t allocatedBytes() const noexcept;

    const KVCache& cache() const noexcept;
    const CudaContext& context() const noexcept;

private:
    // 模型必须在 Session 的整个生命周期内保持有效
    const NativeModel& model_;

    int64_t batchSize_;
    int64_t promptLength_;

    KVCache cache_;

    // Prefill 和 Decode 各自拥有固定 Shape 的 Workspace
    DecoderLayerWorkspace prefillWorkspace_;
    DecoderLayerWorkspace decodeWorkspace_;

    Tensor prefillHidden_;
    Tensor decodeHidden_;

    // 模型最终输出相关空间
    Tensor lastHidden_;
    Tensor finalNorm_;
    Tensor logits_;

    Buffer lmScratch_;

    const Tensor& forward(
        const Tensor& inputIds,
        Tensor& hidden,
        DecoderLayerWorkspace& workspace,
        bool isPrefill);
};

} // namespace minillm
