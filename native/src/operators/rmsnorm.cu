#include "operator_utils.h"
#include "minillm/cuda_check.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <limits>

namespace minillm::ops {

namespace {

using detail::require;
using detail::dataPtr;

constexpr int WARP_SIZE = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;

// Warp-level reduction
static __device__ __forceinline__ float warpReduceSum(float sum)
{
    for(int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    {
        sum += __shfl_down_sync(FULL_MASK, sum, offset);
    }

    return sum;
}

// Block-level reduction
template<int BLOCK_SIZE>
static __device__ __forceinline__ float blockReduceInvRms(
    float sum,
    float* sSum,
    int N,
    float eps
)
{
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warp = tid / WARP_SIZE;

    sum = warpReduceSum(sum);

    if(lane == 0)
    {
        sSum[warp] = sum;
    }

    __syncthreads();

    if(warp == 0)
    {
        float blockSum = lane < NUM_WARPS
                       ? sSum[lane]
                       : 0.0f;

        blockSum = warpReduceSum(blockSum);

        if(lane == 0)
        {
            sSum[0] = rsqrtf(
                blockSum / static_cast<float>(N) + eps
            );
        }
    }

    __syncthreads();

    return sSum[0];
}

// Unpack 32-bit data into two FP16 elements
static __device__ __forceinline__ __half2 unpackHalf2(
    unsigned int value
)
{
    __half low = __ushort_as_half(
        static_cast<unsigned short>(value)
    );

    __half high = __ushort_as_half(
        static_cast<unsigned short>(value >> 16)
    );

    return __halves2half2(low, high);
}

// Pack two FP16 elements into 32-bit data
static __device__ __forceinline__ unsigned int packHalf2(
    __half2 value
)
{
    unsigned int low = __half_as_ushort(
        __low2half(value)
    );

    unsigned int high = __half_as_ushort(
        __high2half(value)
    );

    return low | (high << 16);
}

// FP32 sum of squares
static __device__ __forceinline__ float accumulateHalf2(
    float sum,
    unsigned int packed
)
{
    float2 data = __half22float2(
        unpackHalf2(packed)
    );

    sum += data.x * data.x;
    sum += data.y * data.y;

    return sum;
}

// Normalize two FP16 elements
static __device__ __forceinline__ __half2 normalizeHalf2(
    __half2 input,
    __half2 scale,
    float invRms
)
{
    float2 value = __half22float2(input);
    float2 weight = __half22float2(scale);

    // Match Qwen2 RMSNorm rounding order
    __half2 normalized = __floats2half2_rn(
        value.x * invRms,
        value.y * invRms
    );

    float2 data = __half22float2(normalized);

    return __floats2half2_rn(
        data.x * weight.x,
        data.y * weight.y
    );
}

// Normalize packed FP16 elements
static __device__ __forceinline__ unsigned int normalizePackedHalf2(
    unsigned int packedValue,
    unsigned int packedWeight,
    float invRms
)
{
    __half2 result = normalizeHalf2(
        unpackHalf2(packedValue),
        unpackHalf2(packedWeight),
        invRms
    );

    return packHalf2(result);
}

// RMSNorm V5: FP16 uint4
template<int BLOCK_SIZE>
__global__ void rmsnormV5Uint4Kernel(
    const uint4* X,
    const uint4* W,
    uint4* Y,
    int N,
    float eps
)
{
    constexpr int VEC = 8;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    int tid = threadIdx.x;
    int row = blockIdx.x;

    int numVecs = N / VEC;

    int64_t rowOffset =
        static_cast<int64_t>(row) * numVecs;

    __shared__ float sSum[NUM_WARPS];

    // STEP 1: Vectorized sum of squares
    float sum = 0.0f;

    for(int vecCol = tid;
        vecCol < numVecs;
        vecCol += BLOCK_SIZE)
    {
        uint4 value = X[rowOffset + vecCol];

        sum = accumulateHalf2(sum, value.x);
        sum = accumulateHalf2(sum, value.y);
        sum = accumulateHalf2(sum, value.z);
        sum = accumulateHalf2(sum, value.w);
    }

    // STEP 2: Two-level warp reduction
    float invRms = blockReduceInvRms<BLOCK_SIZE>(
        sum, sSum, N, eps
    );

    // STEP 3: Vectorized normalization and store
    for(int vecCol = tid;
        vecCol < numVecs;
        vecCol += BLOCK_SIZE)
    {
        uint4 value = X[rowOffset + vecCol];
        uint4 weight = W[vecCol];

        uint4 result;

        result.x = normalizePackedHalf2(
            value.x, weight.x, invRms
        );

        result.y = normalizePackedHalf2(
            value.y, weight.y, invRms
        );

        result.z = normalizePackedHalf2(
            value.z, weight.z, invRms
        );

        result.w = normalizePackedHalf2(
            value.w, weight.w, invRms
        );

        Y[rowOffset + vecCol] = result;
    }
}

// RMSNorm V5: FP16 half2 fallback
template<int BLOCK_SIZE>
__global__ void rmsnormV5Half2Kernel(
    const __half2* X,
    const __half2* W,
    __half2* Y,
    int N,
    float eps
)
{
    constexpr int VEC = 2;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    int tid = threadIdx.x;
    int row = blockIdx.x;

    int numVecs = N / VEC;

    int64_t rowOffset =
        static_cast<int64_t>(row) * numVecs;

    __shared__ float sSum[NUM_WARPS];

    // STEP 1: Vectorized sum of squares
    float sum = 0.0f;

    for(int vecCol = tid;
        vecCol < numVecs;
        vecCol += BLOCK_SIZE)
    {
        __half2 value = X[rowOffset + vecCol];

        float2 data = __half22float2(value);

        sum += data.x * data.x;
        sum += data.y * data.y;
    }

    // STEP 2: Two-level warp reduction
    float invRms = blockReduceInvRms<BLOCK_SIZE>(
        sum, sSum, N, eps
    );

    // STEP 3: Vectorized normalization and store
    for(int vecCol = tid;
        vecCol < numVecs;
        vecCol += BLOCK_SIZE)
    {
        __half2 value = X[rowOffset + vecCol];
        __half2 weight = W[vecCol];

        Y[rowOffset + vecCol] = normalizeHalf2(
            value, weight, invRms
        );
    }
}

// RMSNorm V5: FP32 float4
template<int BLOCK_SIZE>
__global__ void rmsnormV5Float4Kernel(
    const float4* X,
    const float4* W,
    float4* Y,
    int N,
    float eps
)
{
    constexpr int VEC = 4;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    int tid = threadIdx.x;
    int row = blockIdx.x;

    int numVecs = N / VEC;

    int64_t rowOffset =
        static_cast<int64_t>(row) * numVecs;

    __shared__ float sSum[NUM_WARPS];

    // STEP 1: Vectorized sum of squares
    float sum = 0.0f;

    for(int vecCol = tid;
        vecCol < numVecs;
        vecCol += BLOCK_SIZE)
    {
        float4 value = X[rowOffset + vecCol];

        sum += value.x * value.x;
        sum += value.y * value.y;
        sum += value.z * value.z;
        sum += value.w * value.w;
    }

    // STEP 2: Two-level warp reduction
    float invRms = blockReduceInvRms<BLOCK_SIZE>(
        sum, sSum, N, eps
    );

    // STEP 3: Vectorized normalization and store
    for(int vecCol = tid;
        vecCol < numVecs;
        vecCol += BLOCK_SIZE)
    {
        float4 value = X[rowOffset + vecCol];
        float4 weight = W[vecCol];

        float4 result = make_float4(
            value.x * invRms * weight.x,
            value.y * invRms * weight.y,
            value.z * invRms * weight.z,
            value.w * invRms * weight.w
        );

        Y[rowOffset + vecCol] = result;
    }
}

// RMSNorm V5: Scalar fallback
template<typename T, int BLOCK_SIZE>
__global__ void rmsnormV5ScalarKernel(
    const T* X,
    const T* W,
    T* Y,
    int N,
    float eps
)
{
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    int tid = threadIdx.x;
    int row = blockIdx.x;

    int64_t rowOffset =
        static_cast<int64_t>(row) * N;

    __shared__ float sSum[NUM_WARPS];

    // STEP 1: Scalar sum of squares
    float sum = 0.0f;

    for(int64_t col = tid;
        col < N;
        col += BLOCK_SIZE)
    {
        float value = static_cast<float>(
            X[rowOffset + col]
        );

        sum += value * value;
    }

    // STEP 2: Two-level warp reduction
    float invRms = blockReduceInvRms<BLOCK_SIZE>(
        sum, sSum, N, eps
    );

    // STEP 3: Normalization and store
    for(int64_t col = tid;
        col < N;
        col += BLOCK_SIZE)
    {
        float value = static_cast<float>(
            X[rowOffset + col]
        );

        float weight = static_cast<float>(W[col]);

        T normalized = static_cast<T>(
            value * invRms
        );

        Y[rowOffset + col] = static_cast<T>(
            static_cast<float>(normalized) * weight
        );
    }
}

// Address alignment check
static bool isAligned(
    const void* ptr,
    std::size_t alignment
)
{
    return reinterpret_cast<std::uintptr_t>(ptr)
           % alignment == 0;
}

// Vectorization check
static bool canVectorize(
    const Tensor& X,
    const Tensor& W,
    const Tensor& Y,
    int N,
    int VEC,
    std::size_t alignment
)
{
    return N % VEC == 0 &&
           isAligned(X.data(), alignment) &&
           isAligned(W.data(), alignment) &&
           isAligned(Y.data(), alignment);
}

// Launch kernel with selected block size
template<int BLOCK_SIZE>
static void launchRmsnormV5(
    const Tensor& X,
    const Tensor& W,
    Tensor& Y,
    int M,
    int N,
    float eps,
    cudaStream_t stream
)
{
    if(X.dtype() == DType::FP16)
    {
        // FP16: 128-bit vectorization
        if(canVectorize(X, W, Y, N, 8, alignof(uint4)))
        {
            rmsnormV5Uint4Kernel<BLOCK_SIZE>
                <<<M, BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const uint4*>(
                        dataPtr<__half>(X)
                    ),
                    reinterpret_cast<const uint4*>(
                        dataPtr<__half>(W)
                    ),
                    reinterpret_cast<uint4*>(
                        dataPtr<__half>(Y)
                    ),
                    N,
                    eps
                );
        }
        // FP16: 32-bit vectorization fallback
        else if(canVectorize(X, W, Y, N, 2, alignof(__half2)))
        {
            rmsnormV5Half2Kernel<BLOCK_SIZE>
                <<<M, BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const __half2*>(
                        dataPtr<__half>(X)
                    ),
                    reinterpret_cast<const __half2*>(
                        dataPtr<__half>(W)
                    ),
                    reinterpret_cast<__half2*>(
                        dataPtr<__half>(Y)
                    ),
                    N,
                    eps
                );
        }
        // FP16: Scalar fallback
        else
        {
            rmsnormV5ScalarKernel<__half, BLOCK_SIZE>
                <<<M, BLOCK_SIZE, 0, stream>>>(
                    dataPtr<__half>(X),
                    dataPtr<__half>(W),
                    dataPtr<__half>(Y),
                    N,
                    eps
                );
        }
    }
    else
    {
        // FP32: 128-bit vectorization
        if(canVectorize(X, W, Y, N, 4, alignof(float4)))
        {
            rmsnormV5Float4Kernel<BLOCK_SIZE>
                <<<M, BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const float4*>(
                        dataPtr<float>(X)
                    ),
                    reinterpret_cast<const float4*>(
                        dataPtr<float>(W)
                    ),
                    reinterpret_cast<float4*>(
                        dataPtr<float>(Y)
                    ),
                    N,
                    eps
                );
        }
        // FP32: Scalar fallback
        else
        {
            rmsnormV5ScalarKernel<float, BLOCK_SIZE>
                <<<M, BLOCK_SIZE, 0, stream>>>(
                    dataPtr<float>(X),
                    dataPtr<float>(W),
                    dataPtr<float>(Y),
                    N,
                    eps
                );
        }
    }
}

}  // namespace


void rmsNorm(
    const Tensor& X,
    const Tensor& W,
    Tensor& Y,
    float eps,
    const CudaContext& context
) {
    // 检查输入输出 Tensor
    detail::checkTensor(X, context);
    detail::checkTensor(W, context);
    detail::checkTensor(Y, context);

    require(
        X.dtype() == W.dtype() &&
        X.dtype() == Y.dtype(),
        "RMSNorm dtype mismatch"
    );

    require(
        X.shape() == Y.shape(),
        "RMSNorm output shape mismatch"
    );

    require(
        W.shape().size() == 1,
        "RMSNorm weight must be 1D"
    );

    require(
        &Y != &X && &Y != &W,
        "RMSNorm output alias is not supported"
    );

    require(
        std::isfinite(eps) && eps > 0.0f,
        "Invalid RMSNorm epsilon"
    );

    const int64_t hidden = X.shape().back();

    require(
        hidden > 0 &&
        hidden <= std::numeric_limits<int>::max(),
        "Invalid RMSNorm hidden size"
    );

    require(
        W.numel() == static_cast<std::size_t>(hidden),
        "RMSNorm weight size mismatch"
    );

    const int N = static_cast<int>(hidden);

    const std::size_t rows = X.numel() / N;

    require(
        rows <= static_cast<std::size_t>(
            std::numeric_limits<int>::max()
        ),
        "RMSNorm grid is too large"
    );

    if (rows == 0) {
        return;
    }

    const int M = static_cast<int>(rows);

    // 使用 Context 对应的设备和 Stream
    ScopedCudaDevice guard(
        context.device().index()
    );

    cudaStream_t stream = context.stream();

    // 保留原有 RMSNorm 最终分派策略
    if (
        X.dtype() == DType::FP16 &&
        N == 896 &&
        M > 1
    ) {
        launchRmsnormV5<128>(
            X, W, Y, M, N, eps, stream
        );
    } else {
        launchRmsnormV5<256>(
            X, W, Y, M, N, eps, stream
        );
    }

    CUDA_CHECK(cudaGetLastError());
}

}  // namespace minillm::ops
