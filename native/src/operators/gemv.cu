#include "operator_utils.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <limits>

namespace minillm::ops {

namespace {

using detail::require;
using detail::dataPtr;

constexpr int WARP_SIZE = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;

__device__ __forceinline__ float warpReduceSum(float val)
{
    for(int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    {
        val += __shfl_down_sync(FULL_MASK, val, offset);
    }

    return val;
}

__device__ __forceinline__ float2 unpackPair(unsigned int val)
{
    unsigned short low =
        static_cast<unsigned short>(val & 0xffffu);

    unsigned short high =
        static_cast<unsigned short>(val >> 16);

    return make_float2(
        __half2float(__ushort_as_half(low)),
        __half2float(__ushort_as_half(high))
    );
}

template<int VEC>
__device__ __forceinline__ uint4 loadPacked(
    const __half* ptr)
{
    if constexpr(VEC == 8)
    {
        return *reinterpret_cast<const uint4*>(ptr);
    }
    else if constexpr(VEC == 4)
    {
        uint2 val =
            *reinterpret_cast<const uint2*>(ptr);

        return make_uint4(val.x, val.y, 0, 0);
    }
    else
    {
        unsigned int val =
            *reinterpret_cast<const unsigned int*>(ptr);

        return make_uint4(val, 0, 0, 0);
    }
}

template<int ROWS_PER_WARP>
__device__ __forceinline__ void accumulatePair(
    unsigned int w0,
    unsigned int w1,
    unsigned int x,
    float& sum0,
    float& sum1,
    bool hasRow1)
{
    float2 xv = unpackPair(x);
    float2 wv0 = unpackPair(w0);

    if constexpr(ROWS_PER_WARP == 2)
    {
        if(hasRow1)
        {
            float2 wv1 = unpackPair(w1);

            sum0 = fmaf(wv0.x, xv.x, sum0);
            sum1 = fmaf(wv1.x, xv.x, sum1);

            sum0 = fmaf(wv0.y, xv.y, sum0);
            sum1 = fmaf(wv1.y, xv.y, sum1);

            return;
        }
    }

    sum0 = fmaf(wv0.x, xv.x, sum0);
    sum0 = fmaf(wv0.y, xv.y, sum0);
}

// Path A: Block per Row (V2)
template<int BLOCK_SIZE>
__global__ void gemvFinalBlockKernel(
    const __half* __restrict__ W,
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t K)
{
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    __shared__ float sSum[NUM_WARPS];

    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warpId = tid / WARP_SIZE;

    int64_t row = blockIdx.x;

    const __half* WRow = W + row * K;

    float sum = 0.0f;

    for(int64_t k = tid; k < K; k += BLOCK_SIZE)
    {
        float w = __half2float(WRow[k]);
        float x = __half2float(X[k]);

        sum = fmaf(w, x, sum);
    }

    sum = warpReduceSum(sum);

    if(lane == 0)
    {
        sSum[warpId] = sum;
    }

    __syncthreads();

    if(warpId == 0)
    {
        sum = lane < NUM_WARPS ? sSum[lane] : 0.0f;

        sum = warpReduceSum(sum);

        if(lane == 0)
        {
            Y[row] = __float2half_rn(sum);
        }
    }
}

// Path B/C: Warp per Row / Register Reuse
// ROWS_PER_WARP = 1: V3/V4
// ROWS_PER_WARP = 2: V6
template<int BLOCK_SIZE, int VEC, int ROWS_PER_WARP>
__global__ void gemvFinalWarpKernel(
    const __half* __restrict__ W,
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t N,
    int64_t K)
{
    constexpr int NUM_WARPS =
        BLOCK_SIZE / WARP_SIZE;

    constexpr int ROWS_PER_BLOCK =
        NUM_WARPS * ROWS_PER_WARP;

    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warpId = tid / WARP_SIZE;

    int64_t row0 =
        static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK +
        warpId * ROWS_PER_WARP;

    if(row0 >= N)
    {
        return;
    }

    int64_t row1 = row0 + 1;

    bool hasRow1 =
        ROWS_PER_WARP == 2 && row1 < N;

    const __half* WRow0 = W + row0 * K;

    const __half* WRow1 =
        hasRow1 ? W + row1 * K : nullptr;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for(int64_t k = lane * VEC;
        k < K;
        k += WARP_SIZE * VEC)
    {
        if constexpr(VEC == 1)
        {
            float x = __half2float(X[k]);
            float w0 = __half2float(WRow0[k]);

            sum0 = fmaf(w0, x, sum0);

            if constexpr(ROWS_PER_WARP == 2)
            {
                if(hasRow1)
                {
                    float w1 = __half2float(WRow1[k]);

                    sum1 = fmaf(w1, x, sum1);
                }
            }
        }
        else
        {
            uint4 x = loadPacked<VEC>(X + k);
            uint4 w0 = loadPacked<VEC>(WRow0 + k);

            uint4 w1 = make_uint4(0, 0, 0, 0);

            if constexpr(ROWS_PER_WARP == 2)
            {
                if(hasRow1)
                {
                    w1 = loadPacked<VEC>(WRow1 + k);
                }
            }

            accumulatePair<ROWS_PER_WARP>(
                w0.x, w1.x, x.x,
                sum0, sum1, hasRow1
            );

            if constexpr(VEC >= 4)
            {
                accumulatePair<ROWS_PER_WARP>(
                    w0.y, w1.y, x.y,
                    sum0, sum1, hasRow1
                );
            }

            if constexpr(VEC == 8)
            {
                accumulatePair<ROWS_PER_WARP>(
                    w0.z, w1.z, x.z,
                    sum0, sum1, hasRow1
                );

                accumulatePair<ROWS_PER_WARP>(
                    w0.w, w1.w, x.w,
                    sum0, sum1, hasRow1
                );
            }
        }
    }

    sum0 = warpReduceSum(sum0);

    if constexpr(ROWS_PER_WARP == 2)
    {
        if(hasRow1)
        {
            sum1 = warpReduceSum(sum1);
        }
    }

    if(lane == 0)
    {
        Y[row0] = __float2half_rn(sum0);

        if constexpr(ROWS_PER_WARP == 2)
        {
            if(hasRow1)
            {
                Y[row1] = __float2half_rn(sum1);
            }
        }
    }
}

// ROWS_PER_WARP dispatch
template<int BLOCK_SIZE, int VEC>
void launchWarpKernel(
    const __half* W,
    const __half* X,
    __half* Y,
    int64_t N,
    int64_t K,
    int rowsPerWarp,
    int gridSize,
    cudaStream_t stream)
{
    if(rowsPerWarp == 1)
    {
        gemvFinalWarpKernel<BLOCK_SIZE, VEC, 1>
            <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                W, X, Y, N, K
            );
    }
    else
    {
        gemvFinalWarpKernel<BLOCK_SIZE, VEC, 2>
            <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                W, X, Y, N, K
            );
    }
}

// VEC dispatch
template<int BLOCK_SIZE>
void launchConfig(
    const __half* W,
    const __half* X,
    __half* Y,
    int64_t N,
    int64_t K,
    int vec,
    int rowsPerWarp,
    int gridSize,
    cudaStream_t stream)
{
    if(rowsPerWarp == 0)
    {
        gemvFinalBlockKernel<BLOCK_SIZE>
            <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                W, X, Y, K
            );

        return;
    }

    switch(vec)
    {
        case 1:
            launchWarpKernel<BLOCK_SIZE, 1>(
                W, X, Y, N, K,
                rowsPerWarp, gridSize, stream
            );
            break;

        case 2:
            launchWarpKernel<BLOCK_SIZE, 2>(
                W, X, Y, N, K,
                rowsPerWarp, gridSize, stream
            );
            break;

        case 4:
            launchWarpKernel<BLOCK_SIZE, 4>(
                W, X, Y, N, K,
                rowsPerWarp, gridSize, stream
            );
            break;

        case 8:
            launchWarpKernel<BLOCK_SIZE, 8>(
                W, X, Y, N, K,
                rowsPerWarp, gridSize, stream
            );
            break;
    }
}

static bool isAligned(const void* ptr, int64_t alignment)
{
    return reinterpret_cast<std::uintptr_t>(ptr)
        % alignment == 0;
}

} // namespace

// 原生 GEMV 接口
void gemv(
    const Tensor& W,
    const Tensor& X,
    Tensor& Y,
    const CudaContext& context
)
{
    // 检查输入输出 Tensor
    detail::checkTensor(W, context);
    detail::checkTensor(X, context);
    detail::checkTensor(Y, context);

    require(
        W.dtype() == DType::FP16 &&
        X.dtype() == DType::FP16 &&
        Y.dtype() == DType::FP16,
        "GEMV requires FP16 tensors"
    );

    require(
        W.ndim() == 2 &&
        X.ndim() == 1 &&
        Y.ndim() == 1,
        "Expected W[N,K], X[K], Y[N]"
    );

    const int64_t N = W.shape()[0];
    const int64_t K = W.shape()[1];

    require(
        X.shape()[0] == K &&
        Y.shape()[0] == N,
        "GEMV shape mismatch"
    );

    require(
        &Y != &W && &Y != &X,
        "GEMV output alias is not supported"
    );

    if (N == 0)
        return;

    ScopedCudaDevice guard(
        context.device().index()
    );

    cudaStream_t stream = context.stream();

    // K 为零时，输出全部置零
    if (K == 0)
    {
        CUDA_CHECK(
            cudaMemsetAsync(
                Y.data(),
                0,
                Y.nbytes(),
                stream
            )
        );

        return;
    }

    int blockSize = 128;
    int vec = 8;
    int rowsPerWarp = 1;

    // Shape dispatch
    if(N <= 512 && K >= 4096)
    {
        if(N <= 160)
        {
            blockSize = 512;
        }
        else if(N <= 320)
        {
            blockSize = 256;
        }
        else
        {
            blockSize = 128;
        }

        vec = 1;
        rowsPerWarp = 0;
    }
    else if(K % 2 != 0)
    {
        blockSize = 512;
        vec = 1;
        rowsPerWarp = 1;
    }
    else if(N <= 8192 && K == 1024)
    {
        blockSize = 256;
        vec = 8;
        rowsPerWarp = 1;
    }
    else if(N >= 2048 && N < 3072 && K < 1024)
    {
        blockSize = 64;
        vec = 4;
        rowsPerWarp = 1;
    }
    else if(N <= 1024 && K >= 1024 && K <= 2048)
    {
        blockSize = 256;
        vec = 8;
        rowsPerWarp = 1;
    }
    else if(N > 1024 && N <= 2048 &&
            K >= 1024 && K <= 2048)
    {
        blockSize = 512;
        vec = 8;
        rowsPerWarp = 1;
    }
    else if(K <= 1024)
    {
        if(N >= 32768)
        {
            blockSize = 128;
            vec = 1;
            rowsPerWarp = 1;
        }
        else if(N >= 2048)
        {
            blockSize = 128;
            vec = 2;
            rowsPerWarp = 2;
        }
        else if(N <= 256)
        {
            blockSize = 128;
            vec = 4;
            rowsPerWarp = 1;
        }
        else
        {
            blockSize = 64;
            vec = 4;
            rowsPerWarp = 1;
        }
    }
    else if(K <= 8192 && N >= 2048)
    {
        blockSize = 128;
        vec = 8;
        rowsPerWarp = 2;
    }

    // Alignment fallback
    if(N > 0 && K > 0)
    {
        const void* WPtr = W.data();
        const void* XPtr = X.data();

        while(vec > 1)
        {
            int64_t alignment = vec * sizeof(__half);

            if(K % vec == 0 &&
               isAligned(WPtr, alignment) &&
               isAligned(XPtr, alignment))
            {
                break;
            }

            vec /= 2;
        }
    }

    // 获取原生 CUDA 数据指针
    const __half* WPtr =
        detail::dataPtr<__half>(W);

    const __half* XPtr =
        detail::dataPtr<__half>(X);

    __half* YPtr =
        detail::dataPtr<__half>(Y);

    const int64_t rowsPerBlock =
        rowsPerWarp == 0
        ? 1
        : blockSize / WARP_SIZE * rowsPerWarp;

    const int64_t grid =
        (N - 1) / rowsPerBlock + 1;

    detail::require(
        grid <= std::numeric_limits<int>::max(),
        "GEMV grid size overflow"
    );

    const int gridSize =
        static_cast<int>(grid);

    // 根据原有配置启动 Kernel
    switch (blockSize)
    {
        case 64:
            launchConfig<64>(
                WPtr, XPtr, YPtr, N, K,
                vec, rowsPerWarp,
                gridSize, stream
            );
            break;

        case 128:
            launchConfig<128>(
                WPtr, XPtr, YPtr, N, K,
                vec, rowsPerWarp,
                gridSize, stream
            );
            break;

        case 256:
            launchConfig<256>(
                WPtr, XPtr, YPtr, N, K,
                vec, rowsPerWarp,
                gridSize, stream
            );
            break;

        case 512:
            launchConfig<512>(
                WPtr, XPtr, YPtr, N, K,
                vec, rowsPerWarp,
                gridSize, stream
            );
            break;

        default:
            detail::require(
                false,
                "Invalid GEMV block size"
            );
    }

    CUDA_CHECK(cudaGetLastError());
}

} // namespace minillm::ops
