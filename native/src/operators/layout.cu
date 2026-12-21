#include "operator_utils.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <vector>

namespace minillm::ops {
namespace {

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_SIZE = 256;

constexpr int WARPS_PER_BLOCK =
    BLOCK_SIZE / WARP_SIZE;

constexpr std::size_t MAX_BLOCKS = 65535;

// ============================================================
// BSHD 与 BHSD 布局转换 Kernel
// ============================================================

template<bool TO_BHSD>
__global__ void layoutKernel(
    const uint16_t* input,
    uint16_t* output,
    std::size_t numHeads,
    std::size_t S,
    std::size_t H,
    std::size_t D)
{
    const int lane = threadIdx.x % WARP_SIZE;

    // 当前 Warp 的全局编号
    const std::size_t warpIndex =
        static_cast<std::size_t>(blockIdx.x)
        * WARPS_PER_BLOCK +
        threadIdx.x / WARP_SIZE;

    const std::size_t warpStride =
        static_cast<std::size_t>(gridDim.x)
        * WARPS_PER_BLOCK;

    // 一个 Warp 负责搬运一个完整 Head
    for (std::size_t index = warpIndex;
         index < numHeads;
         index += warpStride)
    {
        std::size_t b;
        std::size_t s;
        std::size_t h;

        std::size_t outputIndex;

        if constexpr (TO_BHSD) {
            // BSHD -> BHSD
            h = index % H;
            s = (index / H) % S;
            b = index / (S * H);

            outputIndex =
                (b * H + h) * S + s;
        }
        else {
            // BHSD -> BSHD
            s = index % S;
            h = (index / S) % H;
            b = index / (H * S);

            outputIndex =
                (b * S + s) * H + h;
        }

        const std::size_t inputOffset =
            index * D;

        const std::size_t outputOffset =
            outputIndex * D;

        // Warp 内线程并行搬运 Head 内部元素
        for (std::size_t d = lane;
             d < D;
             d += WARP_SIZE)
        {
            output[outputOffset + d] =
                input[inputOffset + d];
        }
    }
}

// ============================================================
// 布局转换公共接口
// ============================================================

template<bool TO_BHSD>
void convertLayout(
    const Tensor& input,
    Tensor& output,
    const CudaContext& context)
{
    detail::checkTensor(input, context);
    detail::checkTensor(output, context);

    detail::require(
        input.dtype() == DType::FP16 &&
        output.dtype() == DType::FP16,
        "Layout conversion requires FP16");

    detail::require(
        input.ndim() == 4 &&
        output.ndim() == 4,
        "Layout conversion requires 4D tensors");

    const int64_t B = input.shape()[0];

    const int64_t S = TO_BHSD
        ? input.shape()[1]
        : input.shape()[2];

    const int64_t H = TO_BHSD
        ? input.shape()[2]
        : input.shape()[1];

    const int64_t D = input.shape()[3];

    detail::require(
        H > 0 && D > 0,
        "Invalid head dimensions");

    std::vector<int64_t> expectedShape;

    if constexpr (TO_BHSD) {
        expectedShape = {B, H, S, D};
    }
    else {
        expectedShape = {B, S, H, D};
    }

    detail::require(
        output.shape() == expectedShape,
        "Layout output shape mismatch");

    // 零元素 Tensor 不需要执行 Kernel
    if (input.numel() == 0) {
        return;
    }

    // 仅有一个 Head 或一个 Token 时，
    // 两种布局的实际数据顺序相同
    const bool sameOrder = S == 1 || H == 1;

    if (input.data() == output.data()) {
        detail::require(
            sameOrder,
            "In-place layout transpose is not supported");

        return;
    }

    ScopedCudaDevice guard(context.device().index());

    // 数据顺序相同，直接执行设备内部复制
    if (sameOrder) {
        CUDA_CHECK(cudaMemcpyAsync(
            output.data(),
            input.data(),
            input.nbytes(),
            cudaMemcpyDeviceToDevice,
            context.stream()));

        return;
    }

    const std::size_t numHeads =
        input.numel() / static_cast<std::size_t>(D);

    const std::size_t requiredBlocks =
        numHeads / WARPS_PER_BLOCK +
        (numHeads % WARPS_PER_BLOCK != 0);

    const unsigned int blocks =
        static_cast<unsigned int>(
            std::min(requiredBlocks, MAX_BLOCKS));

    layoutKernel<TO_BHSD><<<
        blocks,
        BLOCK_SIZE,
        0,
        context.stream()
    >>>(
        detail::dataPtr<uint16_t>(input),
        detail::dataPtr<uint16_t>(output),
        numHeads,
        static_cast<std::size_t>(S),
        static_cast<std::size_t>(H),
        static_cast<std::size_t>(D));

    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void bshdToBhsd(
    const Tensor& input,
    Tensor& output,
    const CudaContext& context)
{
    convertLayout<true>(
        input, output, context);
}

void bhsdToBshd(
    const Tensor& input,
    Tensor& output,
    const CudaContext& context)
{
    convertLayout<false>(
        input, output, context);
}

}  // namespace minillm::ops
