#pragma once

#include "minillm/model_config.h"
#include "minillm/tensor.h"
#include "minillm/cuda_context.h"

#include <cstdint>
#include <cstddef>
#include <vector>

namespace minillm {

class KVCache {
public:
    KVCache(
        const ModelConfig& config,
        int64_t batchSize,
        int64_t maxSeqLen,
        const CudaContext& context);

    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;

    // 开始一轮推理
    void beginStep(int64_t numTokens);

    // 向当前 Transformer Layer 追加 K 和 V
    void append(
        int64_t layerIndex,
        const Tensor& k,
        const Tensor& v,
        const CudaContext& context);

    // 全部层更新完成后提交本轮长度
    void commitStep();

    // 放弃本轮更新
    void abortStep() noexcept;

    // 清空逻辑长度，保留已经分配的显存
    void reset() noexcept;

    // 获取实际 KV Cache Tensor
    const Tensor& key(int64_t layerIndex) const;
    const Tensor& value(int64_t layerIndex) const;

    // 获取当前层有效长度
    int64_t layerLength(int64_t layerIndex) const;

    int64_t seqLen() const noexcept;
    int64_t capacity() const noexcept;
    int64_t batchSize() const noexcept;
    int64_t numLayers() const noexcept;

    std::size_t allocatedBytes() const noexcept;

    bool stepActive() const noexcept;

private:
    struct LayerStorage {
        Tensor key;
        Tensor value;
    };

    const LayerStorage& checkedLayer(
        int64_t layerIndex) const;

    int64_t batchSize_;
    int64_t maxSeqLen_;
    int64_t numKVHeads_;
    int64_t headDim_;

    Device device_;
    cudaStream_t stream_;

    // 每一层独立保存一组 K、V
    std::vector<LayerStorage> layers_;

    // 已经完成所有层更新的有效长度
    int64_t seqLen_ = 0;

    // 当前轮需要追加的 Token 数量
    int64_t activeTokens_ = 0;

    // 下一次应该更新的 Layer 编号
    int64_t nextLayer_ = 0;

    std::size_t allocatedBytes_ = 0;
};

}  // namespace minillm
