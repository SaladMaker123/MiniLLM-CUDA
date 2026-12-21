#include "minillm/kv_cache.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace minillm {
namespace {

constexpr int BLOCK_SIZE = 256;
constexpr std::size_t MAX_BLOCKS = 65535;

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

// ============================================================
// 将本轮 K、V 数据追加到固定容量的 KV Cache
//
// 输入： [B, H, S, D]
// Cache：[B, H, C, D]
// ============================================================

__global__ void appendKVKernel(
    const uint16_t* k,
    const uint16_t* v,
    uint16_t* kCache,
    uint16_t* vCache,
    std::size_t startPos,
    std::size_t S,
    std::size_t C,
    std::size_t D,
    std::size_t count)
{
    const std::size_t start =
        static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;

    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x)
        * blockDim.x;

    const std::size_t inputHeadStride = S * D;

    const std::size_t cacheHeadStride = C * D;

    for (std::size_t i = start;
         i < count;
         i += stride)
    {
        // 当前属于哪个 Batch、Head
        const std::size_t group =
            i / inputHeadStride;

        // 当前元素在输入 Head 内的偏移
        const std::size_t offset =
            i % inputHeadStride;

        // 计算目标 Cache 中的实际偏移
        const std::size_t dst =
            group * cacheHeadStride +
            startPos * D +
            offset;

        kCache[dst] = k[i];
        vCache[dst] = v[i];
    }
}

void checkInput(
    const Tensor& tensor,
    const std::vector<int64_t>& shape,
    Device device)
{
    require(
        tensor.shape() == shape,
        "KV input shape mismatch");

    require(
        tensor.dtype() == DType::FP16,
        "KV Cache requires FP16");

    require(
        tensor.device() == device,
        "KV input device mismatch");

    require(
        tensor.isContiguous(),
        "KV input must be contiguous");
}

}  // namespace

KVCache::KVCache(
    const ModelConfig& config,
    int64_t batchSize,
    int64_t maxSeqLen,
    const CudaContext& context)
    : batchSize_(batchSize),
      maxSeqLen_(maxSeqLen),
      numKVHeads_(config.numKeyValueHeads),
      headDim_(config.headDim),
      device_(context.device()),
      stream_(context.stream())
{
    require(
        batchSize_ > 0,
        "Invalid KV Cache batch size");

    require(
        maxSeqLen_ > 0 &&
        maxSeqLen_ <= config.maxPositionEmbeddings,
        "Invalid KV Cache capacity");

    require(
        config.numHiddenLayers > 0 &&
        numKVHeads_ > 0 &&
        headDim_ > 0,
        "Invalid KV Cache dimensions");

    // 为每一层提前分配固定容量
    const std::vector<int64_t> shape = {
        batchSize_,
        numKVHeads_,
        maxSeqLen_,
        headDim_
    };

    layers_.reserve(
        static_cast<std::size_t>(
            config.numHiddenLayers));

    for (int64_t i = 0;
         i < config.numHiddenLayers;
         ++i)
    {
        LayerStorage layer;

        layer.key = Tensor(
            shape, DType::FP16, device_);

        layer.value = Tensor(
            shape, DType::FP16, device_);

        require(
            layer.key.nbytes() <=
                std::numeric_limits<std::size_t>::max() / 2,
            "KV Cache size overflow");

        const std::size_t layerBytes =
            layer.key.nbytes() * 2;

        require(
            allocatedBytes_ <=
                std::numeric_limits<std::size_t>::max()
                - layerBytes,
            "KV Cache total size overflow");

        allocatedBytes_ += layerBytes;

        layers_.push_back(std::move(layer));
    }
}

void KVCache::beginStep(int64_t numTokens)
{
    require(
        activeTokens_ == 0,
        "A KV Cache step is already active");

    require(
        numTokens > 0,
        "Invalid step token count");

    require(
        numTokens <= maxSeqLen_ - seqLen_,
        "KV Cache capacity exceeded");

    activeTokens_ = numTokens;
    nextLayer_ = 0;
}

void KVCache::append(
    int64_t layerIndex,
    const Tensor& k,
    const Tensor& v,
    const CudaContext& context)
{
    require(
        activeTokens_ > 0,
        "No active KV Cache step");

    require(
        layerIndex >= 0 &&
        layerIndex < numLayers(),
        "Invalid layer index");

    require(
        layerIndex == nextLayer_,
        "Unexpected layer update order");

    require(
        context.device() == device_ &&
        context.stream() == stream_,
        "KV Cache context mismatch");

    const std::vector<int64_t> expectedShape = {
        batchSize_,
        numKVHeads_,
        activeTokens_,
        headDim_
    };

    checkInput(k, expectedShape, device_);
    checkInput(v, expectedShape, device_);

    auto& layer =
        layers_[static_cast<std::size_t>(layerIndex)];

    require(
        k.data() != layer.key.data() &&
        k.data() != layer.value.data() &&
        v.data() != layer.key.data() &&
        v.data() != layer.value.data(),
        "KV Cache input alias is not supported");

    ScopedCudaDevice guard(device_.index());

    const std::size_t count = k.numel();

    const unsigned int blocks =
        static_cast<unsigned int>(
            std::min(
                count / BLOCK_SIZE +
                (count % BLOCK_SIZE != 0),
                MAX_BLOCKS));

    // 在同一个 Stream 中追加 K、V
    appendKVKernel<<<
        blocks,
        BLOCK_SIZE,
        0,
        context.stream()
    >>>(
        static_cast<const uint16_t*>(k.data()),
        static_cast<const uint16_t*>(v.data()),
        static_cast<uint16_t*>(layer.key.data()),
        static_cast<uint16_t*>(layer.value.data()),
        static_cast<std::size_t>(seqLen_),
        static_cast<std::size_t>(activeTokens_),
        static_cast<std::size_t>(maxSeqLen_),
        static_cast<std::size_t>(headDim_),
        count);

    CUDA_CHECK(cudaGetLastError());

    // 当前 Layer 的更新已经提交到 Stream
    ++nextLayer_;
}

void KVCache::commitStep()
{
    require(
        activeTokens_ > 0,
        "No active KV Cache step");

    require(
        nextLayer_ == numLayers(),
        "Not all KV Cache layers have been updated");

    // 仅在全部层完成追加后更新全局长度
    seqLen_ += activeTokens_;

    activeTokens_ = 0;
    nextLayer_ = 0;
}

void KVCache::abortStep() noexcept
{
    // 未提交的数据不再计入有效区间
    activeTokens_ = 0;
    nextLayer_ = 0;
}

void KVCache::reset() noexcept
{
    abortStep();

    seqLen_ = 0;
}

const KVCache::LayerStorage& KVCache::checkedLayer(
    int64_t layerIndex) const
{
    require(
        layerIndex >= 0 &&
        layerIndex < numLayers(),
        "Invalid layer index");

    return layers_[
        static_cast<std::size_t>(layerIndex)];
}

const Tensor& KVCache::key(int64_t layerIndex) const
{
    return checkedLayer(layerIndex).key;
}

const Tensor& KVCache::value(int64_t layerIndex) const
{
    return checkedLayer(layerIndex).value;
}

int64_t KVCache::layerLength(
    int64_t layerIndex) const
{
    checkedLayer(layerIndex);

    // 当前轮已更新的层，包含本轮新 Token
    if (activeTokens_ > 0 &&
        layerIndex < nextLayer_) {
        return seqLen_ + activeTokens_;
    }

    return seqLen_;
}

int64_t KVCache::seqLen() const noexcept
{
    return seqLen_;
}

int64_t KVCache::capacity() const noexcept
{
    return maxSeqLen_;
}

int64_t KVCache::batchSize() const noexcept
{
    return batchSize_;
}

int64_t KVCache::numLayers() const noexcept
{
    return static_cast<int64_t>(layers_.size());
}

std::size_t KVCache::allocatedBytes() const noexcept
{
    return allocatedBytes_;
}

bool KVCache::stepActive() const noexcept
{
    return activeTokens_ > 0;
}

}  // namespace minillm
