#include "minillm/rope_table.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace minillm {
namespace {

constexpr int BLOCK_SIZE = 256;
constexpr std::size_t MAX_BLOCKS = 65535;

// 从完整参数表提取当前序列对应的 COS 和 SIN
__global__ void gatherRopeKernel(
    const uint16_t* cosTable,
    const uint16_t* sinTable,
    uint16_t* cos,
    uint16_t* sin,
    std::size_t startPos,
    std::size_t S,
    std::size_t halfD,
    std::size_t count)
{
    const std::size_t start =
        static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;

    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x)
        * blockDim.x;

    for (std::size_t i = start;
         i < count;
         i += stride)
    {
        // 展平后的 Token 编号
        const std::size_t token = i / halfD;

        // Head 内的元素对编号
        const std::size_t pair = i % halfD;

        // 不同 Batch 使用相同的位置范围
        const std::size_t position =
            startPos + token % S;

        // 完整 RoPE Table 中的偏移
        const std::size_t index =
            position * halfD + pair;

        cos[i] = cosTable[index];
        sin[i] = sinTable[index];
    }
}

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

void checkOutput(
    const Tensor& tensor,
    const std::vector<int64_t>& shape,
    const CudaContext& context)
{
    require(
        tensor.shape() == shape,
        "Invalid RoPE output shape");

    require(
        tensor.dtype() == DType::FP16,
        "RoPE Table requires FP16");

    require(
        tensor.device() == context.device(),
        "Invalid RoPE output device");

    require(
        tensor.isContiguous(),
        "RoPE output must be contiguous");
}

}  // namespace

RopeTable::RopeTable(
    const ModelConfig& config,
    int64_t maxSeqLen,
    Device device)
    : maxSeqLen_(maxSeqLen),
      headDim_(config.headDim)
{
    // 1. 检查参数
    require(
        device.isCUDA(),
        "RoPE Table must reside on GPU");

    require(
        maxSeqLen_ > 0 &&
        maxSeqLen_ <= config.maxPositionEmbeddings,
        "Invalid RoPE capacity");

    require(
        headDim_ > 0 && headDim_ % 2 == 0,
        "Invalid RoPE head dimension");

    const float theta =
        static_cast<float>(config.ropeTheta);

    require(
        std::isfinite(theta) && theta > 0.0f,
        "Invalid RoPE theta");

    const int64_t halfD = headDim_ / 2;

    // 2. 创建 CPU 参数表
    Tensor cosCpu(
        {maxSeqLen_, halfD},
        DType::FP16,
        Device::cpu());

    Tensor sinCpu(
        {maxSeqLen_, halfD},
        DType::FP16,
        Device::cpu());

    auto* cosPtr =
        static_cast<__half*>(cosCpu.data());

    auto* sinPtr =
        static_cast<__half*>(sinCpu.data());

    // 3. 预计算每对元素的基础频率
    std::vector<float> invFreq(halfD);

    for (int64_t i = 0; i < halfD; ++i) {
        const float exponent =
            static_cast<float>(2 * i) /
            static_cast<float>(headDim_);

        invFreq[i] =
            1.0f / std::pow(theta, exponent);

        require(
            std::isfinite(invFreq[i]),
            "Invalid RoPE frequency");
    }

    // 4. 计算所有位置的 COS 和 SIN
    for (int64_t p = 0; p < maxSeqLen_; ++p) {
        for (int64_t i = 0; i < halfD; ++i) {

            // 使用 FP32 计算旋转角度
            const float angle =
                static_cast<float>(p) * invFreq[i];

            require(
                std::isfinite(angle),
                "Invalid RoPE angle");

            const std::size_t index =
                static_cast<std::size_t>(p) * halfD + i;

            // 保存为 FP16
            cosPtr[index] =
                __float2half_rn(std::cos(angle));

            sinPtr[index] =
                __float2half_rn(std::sin(angle));
        }
    }

    // 5. 将参数表传输到 GPU
    cosTable_ = cosCpu.to(device);
    sinTable_ = sinCpu.to(device);
}

const Tensor& RopeTable::cosTable() const noexcept
{
    return cosTable_;
}

const Tensor& RopeTable::sinTable() const noexcept
{
    return sinTable_;
}

int64_t RopeTable::capacity() const noexcept
{
    return maxSeqLen_;
}

int64_t RopeTable::headDim() const noexcept
{
    return headDim_;
}

void RopeTable::gather(
    int64_t startPos,
    int64_t B,
    int64_t S,
    Tensor& cos,
    Tensor& sin,
    const CudaContext& context) const
{
    require(
        B > 0 && S > 0,
        "Invalid RoPE batch or sequence length");

    require(
        startPos >= 0 &&
        startPos < maxSeqLen_ &&
        S <= maxSeqLen_ - startPos,
        "RoPE position exceeds capacity");

    require(
        B <= std::numeric_limits<int64_t>::max() / S,
        "RoPE token count overflow");

    require(
        cosTable_.device() == context.device(),
        "RoPE Table device mismatch");

    const int64_t halfD = headDim_ / 2;

    const std::vector<int64_t> shape = {
        B * S, halfD
    };

    checkOutput(cos, shape, context);
    checkOutput(sin, shape, context);

    require(
        cos.data() != sin.data(),
        "RoPE outputs must be independent");

    require(
        cos.data() != cosTable_.data() &&
        cos.data() != sinTable_.data() &&
        sin.data() != cosTable_.data() &&
        sin.data() != sinTable_.data(),
        "Cannot overwrite RoPE Table");

    ScopedCudaDevice guard(context.device().index());

    const std::size_t count = cos.numel();

    const unsigned int blocks =
        static_cast<unsigned int>(
            std::min(
                count / BLOCK_SIZE +
                (count % BLOCK_SIZE != 0),
                MAX_BLOCKS));

    gatherRopeKernel<<<
        blocks,
        BLOCK_SIZE,
        0,
        context.stream()
    >>>(
        static_cast<const uint16_t*>(cosTable_.data()),
        static_cast<const uint16_t*>(sinTable_.data()),
        static_cast<uint16_t*>(cos.data()),
        static_cast<uint16_t*>(sin.data()),
        static_cast<std::size_t>(startPos),
        static_cast<std::size_t>(S),
        static_cast<std::size_t>(halfD),
        count);

    CUDA_CHECK(cudaGetLastError());
}

}  // namespace minillm
