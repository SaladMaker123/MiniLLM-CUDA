#include "operator_utils.h"
#include "minillm/cuda_check.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <limits>
#include <utility>

namespace minillm::ops {

namespace {

using detail::require;
using detail::dataPtr;



// Address alignment check
static bool isAligned(const void* ptr, size_t alignment)
{
    return reinterpret_cast<uintptr_t>(ptr) % alignment == 0;
}

// Calculate grid size
template<int BLOCK_SIZE>
static int getGridSize(int64_t numElements)
{
    int64_t numBlocks =
        numElements / BLOCK_SIZE
        + (numElements % BLOCK_SIZE != 0);

    require(
        numBlocks <= std::numeric_limits<int>::max(),
        "Grid size is too large"
    );

    return static_cast<int>(numBlocks);
}

// Unpack uint32 to half2
static __device__ __forceinline__
__half2 unpackHalf2(unsigned int value)
{
    __half low = __ushort_as_half(
        static_cast<unsigned short>(value)
    );

    __half high = __ushort_as_half(
        static_cast<unsigned short>(value >> 16)
    );

    return __halves2half2(low, high);
}

// Pack half2 to uint32
static __device__ __forceinline__
unsigned int packHalf2(__half2 value)
{
    unsigned int low = __half_as_ushort(
        __low2half(value)
    );

    unsigned int high = __half_as_ushort(
        __high2half(value)
    );

    return low | (high << 16);
}

// SwiGLU computation for half2
static __device__ __forceinline__
__half2 computeHalf2(__half2 gate, __half2 up)
{
    float2 g = __half22float2(gate);
    float2 u = __half22float2(up);

    float sx = g.x / (1.0f + expf(-g.x));
    float sy = g.y / (1.0f + expf(-g.y));

    __half2 activated = __floats2half2_rn(sx, sy);

    float2 a = __half22float2(activated);

    return __floats2half2_rn(
        a.x * u.x,
        a.y * u.y
    );
}

// SwiGLU computation for packed half2
static __device__ __forceinline__
unsigned int computePackedHalf2(
    unsigned int gate,
    unsigned int up
)
{
    __half2 g = unpackHalf2(gate);
    __half2 u = unpackHalf2(up);

    __half2 y = computeHalf2(g, u);

    return packHalf2(y);
}

// SwiGLU V5: Scalar
template<typename T, int BLOCK_SIZE>
__global__ void swigluV5ScalarKernel(
    const T* G,
    const T* U,
    T* Y,
    int64_t numElements
)
{
    int64_t idx =
        static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE
        + threadIdx.x;

    if(idx >= numElements)
    {
        return;
    }

    float g = static_cast<float>(G[idx]);
    float u = static_cast<float>(U[idx]);

    float silu = g / (1.0f + expf(-g));

    T activated = static_cast<T>(silu);

    Y[idx] = static_cast<T>(
        static_cast<float>(activated) * u
    );
}

// SwiGLU V5: FP16 half2
template<int BLOCK_SIZE>
__global__ void swigluV5Half2Kernel(
    const __half2* G,
    const __half2* U,
    __half2* Y,
    int64_t numVecs
)
{
    int64_t idx =
        static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE
        + threadIdx.x;

    if(idx >= numVecs)
    {
        return;
    }

    Y[idx] = computeHalf2(G[idx], U[idx]);
}

// SwiGLU V5: FP16 uint4
template<int BLOCK_SIZE>
__global__ void swigluV5Uint4Kernel(
    const uint4* G,
    const uint4* U,
    uint4* Y,
    int64_t numVecs
)
{
    int64_t idx =
        static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE
        + threadIdx.x;

    if(idx >= numVecs)
    {
        return;
    }

    uint4 g = G[idx];
    uint4 u = U[idx];

    uint4 y;

    y.x = computePackedHalf2(g.x, u.x);
    y.y = computePackedHalf2(g.y, u.y);
    y.z = computePackedHalf2(g.z, u.z);
    y.w = computePackedHalf2(g.w, u.w);

    Y[idx] = y;
}

// SwiGLU V5: FP32 float4
template<int BLOCK_SIZE>
__global__ void swigluV5Float4Kernel(
    const float4* G,
    const float4* U,
    float4* Y,
    int64_t numVecs
)
{
    int64_t idx =
        static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE
        + threadIdx.x;

    if(idx >= numVecs)
    {
        return;
    }

    float4 g = G[idx];
    float4 u = U[idx];

    float4 y;

    y.x = (g.x / (1.0f + expf(-g.x))) * u.x;
    y.y = (g.y / (1.0f + expf(-g.y))) * u.y;
    y.z = (g.z / (1.0f + expf(-g.z))) * u.z;
    y.w = (g.w / (1.0f + expf(-g.w))) * u.w;

    Y[idx] = y;
}

// Launch selected kernel
template<int BLOCK_SIZE>
static void launchSwiGLU(
    const Tensor& G,
    const Tensor& U,
    Tensor& Y,
    int64_t numElements,
    int64_t vectorWidth,
    cudaStream_t stream
)
{
    // FP16 execution paths
    if(G.dtype() == DType::FP16)
    {
        const __half* g = dataPtr<__half>(G);
        const __half* u = dataPtr<__half>(U);
        __half* y = dataPtr<__half>(Y);

        bool canUint4 =
            numElements % 8 == 0 &&
            isAligned(g, sizeof(uint4)) &&
            isAligned(u, sizeof(uint4)) &&
            isAligned(y, sizeof(uint4));

        bool canHalf2 =
            numElements % 2 == 0 &&
            isAligned(g, sizeof(__half2)) &&
            isAligned(u, sizeof(__half2)) &&
            isAligned(y, sizeof(__half2));

        if(vectorWidth == 0)
        {
            if(canUint4)
            {
                vectorWidth = 8;
            }
            else if(canHalf2)
            {
                vectorWidth = 2;
            }
            else
            {
                vectorWidth = 1;
            }
        }

        if(vectorWidth == 8)
        {
            require(canUint4, "Invalid uint4 alignment or size");

            int64_t numVecs = numElements / 8;
            int gridSize = getGridSize<BLOCK_SIZE>(numVecs);

            swigluV5Uint4Kernel<BLOCK_SIZE>
                <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const uint4*>(g),
                    reinterpret_cast<const uint4*>(u),
                    reinterpret_cast<uint4*>(y),
                    numVecs
                );
        }
        else if(vectorWidth == 2)
        {
            require(canHalf2, "Invalid half2 alignment or size");

            int64_t numVecs = numElements / 2;
            int gridSize = getGridSize<BLOCK_SIZE>(numVecs);

            swigluV5Half2Kernel<BLOCK_SIZE>
                <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const __half2*>(g),
                    reinterpret_cast<const __half2*>(u),
                    reinterpret_cast<__half2*>(y),
                    numVecs
                );
        }
        else
        {
            int gridSize =
                getGridSize<BLOCK_SIZE>(numElements);

            swigluV5ScalarKernel<__half, BLOCK_SIZE>
                <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                    g, u, y, numElements
                );
        }
    }

    // FP32 execution paths
    else
    {
        const float* g = dataPtr<float>(G);
        const float* u = dataPtr<float>(U);
        float* y = dataPtr<float>(Y);

        bool canFloat4 =
            numElements % 4 == 0 &&
            isAligned(g, sizeof(float4)) &&
            isAligned(u, sizeof(float4)) &&
            isAligned(y, sizeof(float4));

        if(vectorWidth == 0)
        {
            vectorWidth = canFloat4 ? 4 : 1;
        }

        if(vectorWidth == 4)
        {
            require(canFloat4, "Invalid float4 alignment or size");

            int64_t numVecs = numElements / 4;
            int gridSize = getGridSize<BLOCK_SIZE>(numVecs);

            swigluV5Float4Kernel<BLOCK_SIZE>
                <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const float4*>(g),
                    reinterpret_cast<const float4*>(u),
                    reinterpret_cast<float4*>(y),
                    numVecs
                );
        }
        else
        {
            int gridSize =
                getGridSize<BLOCK_SIZE>(numElements);

            swigluV5ScalarKernel<float, BLOCK_SIZE>
                <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                    g, u, y, numElements
                );
        }
    }
}

}  // namespace


void swiGLU(
    const Tensor& G,
    const Tensor& U,
    Tensor& Y,
    const CudaContext& context
) {
    detail::checkTensor(G, context);
    detail::checkTensor(U, context);
    detail::checkTensor(Y, context);

    require(
        G.dtype() == U.dtype() &&
        G.dtype() == Y.dtype(),
        "SwiGLU dtype mismatch"
    );

    require(
        G.shape() == U.shape() &&
        G.shape() == Y.shape(),
        "SwiGLU shape mismatch"
    );

    require(
        &Y != &G && &Y != &U,
        "SwiGLU output alias is not supported"
    );

    const int64_t n =
        static_cast<int64_t>(G.numel());

    if (n == 0) {
        return;
    }

    ScopedCudaDevice guard(
        context.device().index()
    );

    cudaStream_t stream = context.stream();

    // 保留原有 Decode 参数分派
    if (
        G.dtype() == DType::FP16 &&
        G.shape().back() == 4864 &&
        n == 4864
    ) {
        launchSwiGLU<64>(
            G, U, Y, n, 1, stream
        );

    // 保留原有 FP32 大规模输入分派
    } else if (
        G.dtype() == DType::FP32 &&
        n >= 2048LL * 4864
    ) {
        launchSwiGLU<512>(
            G, U, Y, n, 1, stream
        );

    // 默认向量化路径
    } else {
        launchSwiGLU<256>(
            G, U, Y, n, 0, stream
        );
    }

    CUDA_CHECK(cudaGetLastError());
}

}  // namespace minillm::ops
