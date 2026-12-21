#include "operator_utils.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <vector>

namespace minillm::ops {
namespace {

constexpr int BLOCK_SIZE = 256;
constexpr std::size_t MAX_BLOCKS = 65535;

// 每个 Block 处理 4096 个 Logits
constexpr std::size_t TILE_SIZE = 4096;

// 保存局部最大值及其对应的 Token ID
struct alignas(16) Candidate {
    float value;
    int64_t index;
};

static_assert(sizeof(Candidate) == 16);

// ============================================================
// Last Token Kernel
// ============================================================

__global__ void lastTokenKernel(
    const uint16_t* input,
    uint16_t* output,
    std::size_t B,
    std::size_t S,
    std::size_t H)
{
    // 一个 Block 负责一个 Batch
    for (std::size_t b = blockIdx.x;
         b < B;
         b += gridDim.x)
    {
        const std::size_t srcOffset =
            (b * S + S - 1) * H;

        const std::size_t dstOffset =
            b * H;

        // 并行复制最后一个 Token 的全部元素
        for (std::size_t h = threadIdx.x;
             h < H;
             h += blockDim.x)
        {
            output[dstOffset + h] =
                input[srcOffset + h];
        }
    }
}

// ============================================================
// Argmax 归约辅助函数
// ============================================================

// 初始化无效候选值
__device__ __forceinline__
Candidate emptyCandidate()
{
    return {
        -CUDART_INF_F,
        INT64_MAX
    };
}

// 比较两个候选值
__device__ __forceinline__
Candidate selectBetter(
    Candidate a,
    Candidate b)
{
    const bool aNan = isnan(a.value);
    const bool bNan = isnan(b.value);

    // 对 NaN 采用确定性的首个下标策略
    if (aNan || bNan) {
        if (aNan && bNan) {
            return a.index <= b.index ? a : b;
        }

        return aNan ? a : b;
    }

    // 最大值相同，选择编号更小的 Token
    if (b.value > a.value ||
        (b.value == a.value && b.index < a.index)) {
        return b;
    }

    return a;
}

// Block 内归约
__device__ __forceinline__
Candidate blockArgmax(
    Candidate local,
    Candidate* shared)
{
    const int tid = threadIdx.x;

    shared[tid] = local;

    __syncthreads();

    for (int offset = BLOCK_SIZE / 2;
         offset > 0;
         offset /= 2)
    {
        if (tid < offset) {
            shared[tid] = selectBetter(
                shared[tid],
                shared[tid + offset]);
        }

        __syncthreads();
    }

    return shared[0];
}

// ============================================================
// Argmax 第一阶段：分块归约
// ============================================================

template<bool DIRECT>
__global__ void argmaxPartialKernel(
    const __half* logits,
    Candidate* partial,
    int64_t* ids,
    std::size_t vocabSize,
    std::size_t tilesPerRow,
    std::size_t totalTiles)
{
    __shared__ Candidate shared[BLOCK_SIZE];

    for (std::size_t tileIndex = blockIdx.x;
         tileIndex < totalTiles;
         tileIndex += gridDim.x)
    {
        const std::size_t row =
            tileIndex / tilesPerRow;

        const std::size_t tile =
            tileIndex % tilesPerRow;

        const std::size_t begin =
            tile * TILE_SIZE;

        const std::size_t end =
            begin + (
                vocabSize - begin < TILE_SIZE
                ? vocabSize - begin
                : TILE_SIZE);

        Candidate best = emptyCandidate();

        // 每个线程寻找自己负责范围内的最大值
        for (std::size_t i = begin + threadIdx.x;
             i < end;
             i += blockDim.x)
        {
            Candidate current{
                __half2float(logits[row * vocabSize + i]),
                static_cast<int64_t>(i)
            };

            best = selectBetter(best, current);
        }

        // 获得当前 Block 的最大值与下标
        const Candidate result =
            blockArgmax(best, shared);

        if (threadIdx.x == 0) {
            if constexpr (DIRECT) {
                // 小词表直接输出最终 Token ID
                ids[row] = result.index;
            }
            else {
                partial[tileIndex] = result;
            }
        }

        __syncthreads();
    }
}

// ============================================================
// Argmax 第二阶段：合并局部结果
// ============================================================

__global__ void argmaxReduceKernel(
    const Candidate* partial,
    int64_t* ids,
    std::size_t B,
    std::size_t tilesPerRow)
{
    __shared__ Candidate shared[BLOCK_SIZE];

    for (std::size_t b = blockIdx.x;
         b < B;
         b += gridDim.x)
    {
        Candidate best = emptyCandidate();

        for (std::size_t tile = threadIdx.x;
             tile < tilesPerRow;
             tile += blockDim.x)
        {
            best = selectBetter(
                best,
                partial[b * tilesPerRow + tile]);
        }

        const Candidate result =
            blockArgmax(best, shared);

        if (threadIdx.x == 0) {
            ids[b] = result.index;
        }

        __syncthreads();
    }
}

std::size_t tileCount(int64_t vocabSize)
{
    return (
        static_cast<std::size_t>(vocabSize - 1)
        / TILE_SIZE + 1
    );
}

}  // namespace

// ============================================================
// Last Token 接口
// ============================================================

void lastToken(
    const Tensor& input,
    Tensor& output,
    const CudaContext& context)
{
    detail::checkTensor(input, context);
    detail::checkTensor(output, context);

    detail::require(
        input.dtype() == DType::FP16 &&
        output.dtype() == DType::FP16,
        "Last Token requires FP16 tensors");

    detail::require(
        input.ndim() == 3,
        "Last Token expects [B,S,H]");

    const int64_t B = input.shape()[0];
    const int64_t S = input.shape()[1];
    const int64_t H = input.shape()[2];

    detail::require(
        S > 0 && H > 0,
        "Invalid Last Token dimensions");

    const std::vector<int64_t> expectedShape = {
        B, 1, H
    };

    detail::require(
        output.shape() == expectedShape,
        "Last Token output shape mismatch");

    if (B == 0) {
        return;
    }

    if (input.data() == output.data()) {
        detail::require(
            S == 1,
            "Invalid Last Token alias");

        return;
    }

    ScopedCudaDevice guard(context.device().index());

    // Decode 输入已经只有一个 Token
    if (S == 1) {
        CUDA_CHECK(cudaMemcpyAsync(
            output.data(),
            input.data(),
            input.nbytes(),
            cudaMemcpyDeviceToDevice,
            context.stream()));

        return;
    }

    const unsigned int blocks =
        static_cast<unsigned int>(
            std::min(
                static_cast<std::size_t>(B),
                MAX_BLOCKS));

    lastTokenKernel<<<
        blocks,
        BLOCK_SIZE,
        0,
        context.stream()
    >>>(
        detail::dataPtr<uint16_t>(input),
        detail::dataPtr<uint16_t>(output),
        static_cast<std::size_t>(B),
        static_cast<std::size_t>(S),
        static_cast<std::size_t>(H));

    CUDA_CHECK(cudaGetLastError());
}

// ============================================================
// Argmax Workspace 查询
// ============================================================

std::size_t argmaxWorkspaceBytes(
    int64_t B,
    int64_t vocabSize)
{
    detail::require(
        B >= 0 && vocabSize > 0,
        "Invalid Argmax dimensions");

    const std::size_t tiles =
        tileCount(vocabSize);

    if (B == 0 || tiles == 1) {
        return 0;
    }

    detail::require(
        static_cast<uint64_t>(B) <=
            std::numeric_limits<std::size_t>::max()
            / sizeof(Candidate) / tiles,
        "Argmax workspace size overflow");

    return static_cast<std::size_t>(B)
        * tiles * sizeof(Candidate);
}

// ============================================================
// Argmax 接口
// ============================================================

void argmax(
    const Tensor& logits,
    Tensor& ids,
    Buffer& workspace,
    const CudaContext& context)
{
    detail::checkTensor(logits, context);

    detail::require(
        logits.dtype() == DType::FP16,
        "Argmax requires FP16 logits");

    detail::require(
        logits.ndim() == 2 ||
        (logits.ndim() == 3 &&
         logits.shape()[1] == 1),
        "Argmax expects [B,V] or [B,1,V]");

    const int64_t B = logits.shape()[0];

    const int64_t V = logits.shape().back();

    const std::vector<int64_t> expectedShape = {
        B, 1
    };

    detail::require(
        ids.shape() == expectedShape,
        "Argmax output shape mismatch");

    detail::require(
        ids.dtype() == DType::INT64,
        "Argmax output must be INT64");

    detail::require(
        ids.device() == context.device() &&
        ids.isContiguous(),
        "Invalid Argmax output tensor");

    const std::size_t workspaceBytes =
        argmaxWorkspaceBytes(B, V);

    if (B == 0) {
        return;
    }

    const std::size_t tiles =
        tileCount(V);

    if (workspaceBytes > 0) {
        detail::require(
            workspace.device() == context.device() &&
            workspace.data() != nullptr &&
            workspace.bytes() >= workspaceBytes,
            "Insufficient Argmax workspace");
    }

    ScopedCudaDevice guard(context.device().index());

    const auto* src =
        detail::dataPtr<__half>(logits);

    auto* dst =
        static_cast<int64_t*>(ids.data());

    const std::size_t totalTiles =
        static_cast<std::size_t>(B) * tiles;

    const unsigned int blocks =
        static_cast<unsigned int>(
            std::min(totalTiles, MAX_BLOCKS));

    if (tiles == 1) {
        // 小词表：直接完成归约
        argmaxPartialKernel<true><<<
            blocks,
            BLOCK_SIZE,
            0,
            context.stream()
        >>>(
            src,
            nullptr,
            dst,
            V,
            tiles,
            totalTiles);

        CUDA_CHECK(cudaGetLastError());

        return;
    }

    // 大词表：分块归约
    auto* partial =
        static_cast<Candidate*>(workspace.data());

    argmaxPartialKernel<false><<<
        blocks,
        BLOCK_SIZE,
        0,
        context.stream()
    >>>(
        src,
        partial,
        dst,
        V,
        tiles,
        totalTiles);

    CUDA_CHECK(cudaGetLastError());

    // 合并所有 Block 的局部结果
    const unsigned int reduceBlocks =
        static_cast<unsigned int>(
            std::min(
                static_cast<std::size_t>(B),
                MAX_BLOCKS));

    argmaxReduceKernel<<<
        reduceBlocks,
        BLOCK_SIZE,
        0,
        context.stream()
    >>>(
        partial,
        dst,
        B,
        tiles);

    CUDA_CHECK(cudaGetLastError());
}

}  // namespace minillm::ops
