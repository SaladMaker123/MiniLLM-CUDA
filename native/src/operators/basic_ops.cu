#include "operator_utils.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <vector>

namespace minillm::ops {
namespace {

constexpr int BLOCK_SIZE = 256;
constexpr std::size_t MAX_BLOCKS = 65535;

// 检查 Tensor 是否符合当前执行环境
void checkBasicTensor(
    const Tensor& tensor,
    DType dtype,
    const CudaContext& context)
{
    detail::require(
        !tensor.shape().empty(),
        "Uninitialized Tensor");

    detail::require(
        tensor.device().isCUDA() &&
        tensor.device() == context.device(),
        "Invalid Tensor device");

    detail::require(
        tensor.dtype() == dtype,
        "Invalid Tensor dtype");

    detail::require(
        tensor.isContiguous(),
        "Tensor must be contiguous");
}

// 计算 Grid 大小
unsigned int elementGrid(std::size_t count)
{
    const std::size_t blocks =
        count / BLOCK_SIZE +
        (count % BLOCK_SIZE != 0);

    return static_cast<unsigned int>(
        std::min(blocks, MAX_BLOCKS));
}

// ============================================================
// Embedding Kernel
// ============================================================

__global__ void embeddingKernel(
    const int64_t* ids,
    const __half* weights,
    __half* output,
    std::size_t numTokens,
    std::size_t vocabSize,
    std::size_t hiddenSize)
{
    // 一个 Block 负责一个 Token
    for (std::size_t token = blockIdx.x;
         token < numTokens;
         token += gridDim.x)
    {
        const int64_t id = ids[token];

        const bool valid =
            id >= 0 &&
            static_cast<uint64_t>(id) < vocabSize;

        // Block 内线程并行复制该 Token 的隐藏向量
        for (std::size_t col = threadIdx.x;
             col < hiddenSize;
             col += blockDim.x)
        {
            const std::size_t outIndex =
                token * hiddenSize + col;

            if (valid) {
                const std::size_t weightIndex =
                    static_cast<std::size_t>(id)
                    * hiddenSize + col;

                output[outIndex] = weights[weightIndex];
            }
            else {
                // 防止非法 Token ID 造成越界访问
                output[outIndex] = __float2half_rn(0.0f);
            }
        }
    }
}

// ============================================================
// Residual Add Kernel
// ============================================================

__global__ void residualAddKernel(
    const __half* x,
    const __half* residual,
    __half* output,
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
        output[i] = __hadd(x[i], residual[i]);
    }
}

// ============================================================
// Bias Add Kernel
// ============================================================

__global__ void biasAddKernel(
    const __half* x,
    const __half* bias,
    __half* output,
    std::size_t count,
    std::size_t cols)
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
        // 根据线性编号找到当前元素所在的列
        const std::size_t col = i % cols;

        output[i] = __hadd(x[i], bias[col]);
    }
}

}  // namespace

// ============================================================
// Embedding 接口
// ============================================================

void embedding(
    const Tensor& ids,
    const Tensor& weights,
    Tensor& output,
    const CudaContext& context)
{
    checkBasicTensor(ids, DType::INT64, context);
    checkBasicTensor(weights, DType::FP16, context);
    checkBasicTensor(output, DType::FP16, context);

    detail::require(
        ids.ndim() == 2,
        "Embedding IDs must have shape [B,S]");

    detail::require(
        weights.ndim() == 2,
        "Embedding weights must have shape [V,H]");

    const int64_t V = weights.shape()[0];
    const int64_t H = weights.shape()[1];

    detail::require(
        V > 0 && H > 0,
        "Invalid embedding dimensions");

    const std::vector<int64_t> expectedShape = {
        ids.shape()[0],
        ids.shape()[1],
        H
    };

    detail::require(
        output.shape() == expectedShape,
        "Embedding output shape mismatch");

    if (output.numel() == 0) {
        return;
    }

    detail::require(
        output.data() != weights.data(),
        "Embedding cannot overwrite weights");

    ScopedCudaDevice guard(context.device().index());

    const unsigned int blocks =
        static_cast<unsigned int>(
            std::min(ids.numel(), MAX_BLOCKS));

    embeddingKernel<<<
        blocks,
        BLOCK_SIZE,
        0,
        context.stream()
    >>>(
        detail::dataPtr<int64_t>(ids),
        detail::dataPtr<__half>(weights),
        detail::dataPtr<__half>(output),
        ids.numel(),
        static_cast<std::size_t>(V),
        static_cast<std::size_t>(H));

    CUDA_CHECK(cudaGetLastError());
}

// ============================================================
// Residual Add 接口
// ============================================================

void residualAdd(
    const Tensor& x,
    const Tensor& residual,
    Tensor& output,
    const CudaContext& context)
{
    checkBasicTensor(x, DType::FP16, context);
    checkBasicTensor(residual, DType::FP16, context);
    checkBasicTensor(output, DType::FP16, context);

    detail::require(
        x.shape() == residual.shape() &&
        x.shape() == output.shape(),
        "Residual Add shape mismatch");

    if (output.numel() == 0) {
        return;
    }

    ScopedCudaDevice guard(context.device().index());

    residualAddKernel<<<
        elementGrid(output.numel()),
        BLOCK_SIZE,
        0,
        context.stream()
    >>>(
        detail::dataPtr<__half>(x),
        detail::dataPtr<__half>(residual),
        detail::dataPtr<__half>(output),
        output.numel());

    CUDA_CHECK(cudaGetLastError());
}

// ============================================================
// Bias Add 接口
// ============================================================

void biasAdd(
    const Tensor& x,
    const Tensor& bias,
    Tensor& output,
    const CudaContext& context)
{
    checkBasicTensor(x, DType::FP16, context);
    checkBasicTensor(bias, DType::FP16, context);
    checkBasicTensor(output, DType::FP16, context);

    detail::require(
        x.ndim() >= 2 && bias.ndim() == 1,
        "Invalid Bias Add dimensions");

    detail::require(
        x.shape() == output.shape(),
        "Bias Add output shape mismatch");

    const int64_t cols = x.shape().back();

    detail::require(
        bias.shape()[0] == cols,
        "Bias dimension mismatch");

    if (output.numel() == 0) {
        return;
    }

    detail::require(
        output.data() != bias.data(),
        "Cannot overwrite bias weights");

    ScopedCudaDevice guard(context.device().index());

    biasAddKernel<<<
        elementGrid(output.numel()),
        BLOCK_SIZE,
        0,
        context.stream()
    >>>(
        detail::dataPtr<__half>(x),
        detail::dataPtr<__half>(bias),
        detail::dataPtr<__half>(output),
        output.numel(),
        static_cast<std::size_t>(cols));

    CUDA_CHECK(cudaGetLastError());
}

}  // namespace minillm::ops
