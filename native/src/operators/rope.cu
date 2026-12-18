
#include "operator_utils.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <limits>

namespace minillm::ops {

namespace {

using detail::require;
using detail::dataPtr;

namespace v0 {
// FP32 rotation
static __device__ __forceinline__
void rotatePair(
    float x0,
    float x1,
    float c,
    float s,
    float& y0,
    float& y1
)
{
    y0 = __fsub_rn(__fmul_rn(x0,c), __fmul_rn(x1,s));
    y1 = __fadd_rn(__fmul_rn(x1,c), __fmul_rn(x0,s));
}
// FP16 rotation
static __device__ __forceinline__
void rotatePair(
    __half x0,
    __half x1,
    __half c,
    __half s,
    __half& y0,
    __half& y1
)
{
    y0 = __hsub_rn(__hmul_rn(x0,c), __hmul_rn(x1,s));
    y1 = __hadd_rn(__hmul_rn(x1,c), __hmul_rn(x0,s));
}
// RoPE V0: Scalar Baseline
template <typename T>
__global__ void ropeV0Kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ Cos,
    const T* __restrict__ Sin,
    T* __restrict__ Qout,
    T* __restrict__ Kout,
    int64_t Hq,
    int64_t Hk,
    int64_t D,
    int64_t totalPairs
)
{
    // STEP 1: Global thread index
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= totalPairs)
    {
        return;
    }
    // STEP 2: Thread mapping
    int64_t halfD = D / 2;
    int64_t H = Hq + Hk;

    int64_t pairsPerToken = H * halfD;
    int64_t tokenId = idx / pairsPerToken;
    int64_t headId = (idx % pairsPerToken) / halfD;
    int64_t pairId = idx % halfD;

    // STEP 3: Select Q or K
    const T* X;
    T* Y;
    int64_t offset;
    if(headId < Hq)
    {
        X = Q;
        Y = Qout;
        offset = tokenId * Hq * D + headId * D;
    }else{
        headId -= Hq;
        X = K;
        Y = Kout;
        offset = tokenId * Hk * D + headId * D;
    }
    // STEP 4: Calculate coefficient offset
    int64_t csOffset = tokenId * halfD + pairId;
    // STEP 5: Load input elements
    T x0 = X[offset + pairId];
    T x1 = X[offset + pairId + halfD];
    T c = Cos[csOffset];
    T s = Sin[csOffset];
    // STEP 6: Rotate the pair
    T y0,y1;
    rotatePair(x0, x1, c, s, y0, y1);
    // STEP 7: Store output elements
    Y[offset + pairId] = y0;
    Y[offset + pairId + halfD] = y1;
}


}

namespace v1 {
// FP32 rotation
static __device__ __forceinline__
void rotatePair(
    float x0,
    float x1,
    float c,
    float s,
    float& y0,
    float& y1
)
{
    y0 = __fsub_rn(
        __fmul_rn(x0, c),
        __fmul_rn(x1, s)
    );

    y1 = __fadd_rn(
        __fmul_rn(x1, c),
        __fmul_rn(x0, s)
    );
}

// FP16 rotation
static __device__ __forceinline__
void rotatePair(
    __half x0,
    __half x1,
    __half c,
    __half s,
    __half& y0,
    __half& y1
)
{
    y0 = __hsub_rn(
        __hmul_rn(x0, c),
        __hmul_rn(x1, s)
    );

    y1 = __hadd_rn(
        __hmul_rn(x1, c),
        __hmul_rn(x0, s)
    );
}

// RoPE V1: Template Specialization
template<typename T, int Hq, int Hk, int D>
__global__ void ropeV1Kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ Cos,
    const T* __restrict__ Sin,
    T* __restrict__ Qout,
    T* __restrict__ Kout,
    int64_t totalPairs
)
{
    // STEP 1: Global thread index
    int64_t idx =
        (int64_t)blockIdx.x * blockDim.x
        + threadIdx.x;

    if(idx >= totalPairs)
    {
        return;
    }

    // STEP 2: Thread mapping
    constexpr int64_t halfD = D / 2;
    constexpr int64_t H = Hq + Hk;

    constexpr int64_t pairsPerToken = H * halfD;

    int64_t tokenId = idx / pairsPerToken;

    int64_t headId =
        (idx % pairsPerToken) / halfD;

    int64_t pairId = idx % halfD;

    // STEP 3: Select Q or K
    const T* X;
    T* Y;

    int64_t offset;

    if(headId < Hq)
    {
        X = Q;
        Y = Qout;

        offset = tokenId * Hq * D
                 + headId * D;
    }
    else
    {
        headId -= Hq;

        X = K;
        Y = Kout;

        offset = tokenId * Hk * D
                 + headId * D;
    }

    // STEP 4: Calculate coefficient offset
    int64_t csOffset =
        tokenId * halfD + pairId;

    // STEP 5: Load input elements
    T x0 = X[offset + pairId];
    T x1 = X[offset + pairId + halfD];

    T c = Cos[csOffset];
    T s = Sin[csOffset];

    // STEP 6: Rotate the pair
    T y0, y1;

    rotatePair(x0, x1, c, s, y0, y1);

    // STEP 7: Store output elements
    Y[offset + pairId] = y0;
    Y[offset + pairId + halfD] = y1;
}


// Dispatch specialized kernels
template<typename T>
static void launchRopeV1(
    const T* Q,
    const T* K,
    const T* Cos,
    const T* Sin,
    T* Qout,
    T* Kout,
    int64_t D,
    int64_t totalPairs,
    dim3 grid,
    dim3 block,
    cudaStream_t stream
)
{
    if(D == 64)
    {
        ropeV1Kernel<T, 14, 2, 64>
            <<<grid, block, 0, stream>>>(
                Q,
                K,
                Cos,
                Sin,
                Qout,
                Kout,
                totalPairs
            );
    }
    else
    {
        ropeV1Kernel<T, 14, 2, 128>
            <<<grid, block, 0, stream>>>(
                Q,
                K,
                Cos,
                Sin,
                Qout,
                Kout,
                totalPairs
            );
    }
}



}

namespace v3 {
// Check 16-byte alignment
static bool isAligned16(const void* ptr)
{
    return reinterpret_cast<std::uintptr_t>(ptr)
           % 16 == 0;
}

// FP32 scalar rotation
static __device__ __forceinline__
void rotatePair(
    float x0,
    float x1,
    float c,
    float s,
    float& y0,
    float& y1
)
{
    y0 = __fsub_rn(
        __fmul_rn(x0, c),
        __fmul_rn(x1, s)
    );

    y1 = __fadd_rn(
        __fmul_rn(x1, c),
        __fmul_rn(x0, s)
    );
}

// FP16 scalar rotation
static __device__ __forceinline__
void rotatePair(
    __half x0,
    __half x1,
    __half c,
    __half s,
    __half& y0,
    __half& y1
)
{
    y0 = __hsub_rn(
        __hmul_rn(x0, c),
        __hmul_rn(x1, s)
    );

    y1 = __hadd_rn(
        __hmul_rn(x1, c),
        __hmul_rn(x0, s)
    );
}

// FP32: four pairs per vector
static __device__ __forceinline__
void rotateVector(
    float4 x0,
    float4 x1,
    float4 c,
    float4 s,
    float4& y0,
    float4& y1
)
{
    rotatePair(
        x0.x, x1.x, c.x, s.x,
        y0.x, y1.x
    );

    rotatePair(
        x0.y, x1.y, c.y, s.y,
        y0.y, y1.y
    );

    rotatePair(
        x0.z, x1.z, c.z, s.z,
        y0.z, y1.z
    );

    rotatePair(
        x0.w, x1.w, c.w, s.w,
        y0.w, y1.w
    );
}

// Extract low FP16 element
static __device__ __forceinline__
__half unpackLow(unsigned int value)
{
    return __ushort_as_half(
        static_cast<unsigned short>(value)
    );
}

// Extract high FP16 element
static __device__ __forceinline__
__half unpackHigh(unsigned int value)
{
    return __ushort_as_half(
        static_cast<unsigned short>(value >> 16)
    );
}

// Pack two FP16 elements into 32 bits
static __device__ __forceinline__
unsigned int packHalf(
    __half low,
    __half high
)
{
    return
        static_cast<unsigned int>(
            __half_as_ushort(low)
        )
        |
        (
            static_cast<unsigned int>(
                __half_as_ushort(high)
            ) << 16
        );
}

// Rotate two FP16 pairs
static __device__ __forceinline__
void rotateWord(
    unsigned int x0,
    unsigned int x1,
    unsigned int c,
    unsigned int s,
    unsigned int& y0,
    unsigned int& y1
)
{
    __half y0Low, y1Low;
    __half y0High, y1High;

    rotatePair(
        unpackLow(x0),
        unpackLow(x1),
        unpackLow(c),
        unpackLow(s),
        y0Low,
        y1Low
    );

    rotatePair(
        unpackHigh(x0),
        unpackHigh(x1),
        unpackHigh(c),
        unpackHigh(s),
        y0High,
        y1High
    );

    y0 = packHalf(y0Low, y0High);
    y1 = packHalf(y1Low, y1High);
}

// FP16: eight pairs per vector
static __device__ __forceinline__
void rotateVector(
    uint4 x0,
    uint4 x1,
    uint4 c,
    uint4 s,
    uint4& y0,
    uint4& y1
)
{
    rotateWord(
        x0.x, x1.x, c.x, s.x,
        y0.x, y1.x
    );

    rotateWord(
        x0.y, x1.y, c.y, s.y,
        y0.y, y1.y
    );

    rotateWord(
        x0.z, x1.z, c.z, s.z,
        y0.z, y1.z
    );

    rotateWord(
        x0.w, x1.w, c.w, s.w,
        y0.w, y1.w
    );
}

// RoPE V3: 128-bit Vectorization
template<typename T, typename V, int Hq, int Hk, int D>
__global__ void ropeV3Kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ Cos,
    const T* __restrict__ Sin,
    T* __restrict__ Qout,
    T* __restrict__ Kout,
    int64_t totalGroups
)
{
    // STEP 1: Compile-time constants
    constexpr int VEC = sizeof(V) / sizeof(T);

    constexpr int H = Hq + Hk;
    constexpr int halfD = D / 2;

    static_assert(sizeof(V) == 16);
    static_assert(halfD % VEC == 0);

    constexpr int groupsPerHead =
        halfD / VEC;

    constexpr int groupsPerToken =
        H * groupsPerHead;

    // STEP 2: Global thread index
    int64_t idx =
        (int64_t)blockIdx.x * blockDim.x
        + threadIdx.x;

    if(idx >= totalGroups)
    {
        return;
    }

    // STEP 3: Thread mapping
    int64_t tokenId =
        idx / groupsPerToken;

    int64_t headId =
        (idx % groupsPerToken)
        / groupsPerHead;

    int64_t groupId =
        idx % groupsPerHead;

    int64_t pairBase =
        groupId * VEC;

    // STEP 4: Select Q or K
    const T* X;
    T* Y;

    int64_t offset;

    if(headId < Hq)
    {
        X = Q;
        Y = Qout;

        offset = tokenId * Hq * D
                 + headId * D;
    }
    else
    {
        headId -= Hq;

        X = K;
        Y = Kout;

        offset = tokenId * Hk * D
                 + headId * D;
    }

    // STEP 5: Coefficient offset
    int64_t csOffset =
        tokenId * halfD + pairBase;

    // STEP 6: 128-bit vector loads
    V x0 = *reinterpret_cast<const V*>(
        X + offset + pairBase
    );

    V x1 = *reinterpret_cast<const V*>(
        X + offset + pairBase + halfD
    );

    V c = *reinterpret_cast<const V*>(
        Cos + csOffset
    );

    V s = *reinterpret_cast<const V*>(
        Sin + csOffset
    );

    // STEP 7: Rotate multiple pairs
    V y0, y1;

    rotateVector(x0, x1, c, s, y0, y1);

    // STEP 8: 128-bit vector stores
    *reinterpret_cast<V*>(
        Y + offset + pairBase
    ) = y0;

    *reinterpret_cast<V*>(
        Y + offset + pairBase + halfD
    ) = y1;
}

// Dispatch specialized kernels
template<typename T, typename V>
static void launchRopeV3(
    const T* Q,
    const T* K,
    const T* Cos,
    const T* Sin,
    T* Qout,
    T* Kout,
    int64_t D,
    int64_t totalGroups,
    dim3 grid,
    dim3 block,
    cudaStream_t stream
)
{
    if(D == 64)
    {
        ropeV3Kernel<T, V, 14, 2, 64>
            <<<grid, block, 0, stream>>>(
                Q,
                K,
                Cos,
                Sin,
                Qout,
                Kout,
                totalGroups
            );
    }
    else
    {
        ropeV3Kernel<T, V, 14, 2, 128>
            <<<grid, block, 0, stream>>>(
                Q,
                K,
                Cos,
                Sin,
                Qout,
                Kout,
                totalGroups
            );
    }
}


}


// 计算 Grid 大小
dim3 gridFor(int64_t n, int blockSize) {
    const int64_t blocks =
        n / blockSize + (n % blockSize != 0);

    require(
        blocks <= std::numeric_limits<int>::max(),
        "RoPE grid is too large"
    );

    return dim3(
        static_cast<unsigned int>(blocks)
    );
}

// 统一 RoPE 参数分派
template<typename T, typename V>
void dispatchRope(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& Cos,
    const Tensor& Sin,
    Tensor& QOut,
    Tensor& KOut,
    cudaStream_t stream
) {
    const int64_t tokens = Q.shape()[0];
    const int64_t Hq = Q.shape()[1];
    const int64_t Hk = K.shape()[1];
    const int64_t D = Q.shape()[2];

    const int64_t pairs =
        static_cast<int64_t>(Q.numel() / 2) +
        static_cast<int64_t>(K.numel() / 2);

    const T* q = dataPtr<T>(Q);
    const T* k = dataPtr<T>(K);
    const T* c = dataPtr<T>(Cos);
    const T* s = dataPtr<T>(Sin);

    T* qo = dataPtr<T>(QOut);
    T* ko = dataPtr<T>(KOut);

    const bool specialized =
        Hq == 14 && Hk == 2 &&
        (D == 64 || D == 128);

    // 不满足固定 Head 形状时，回退到 V0
    if (!specialized) {
        constexpr int blockSize = 256;

        v0::ropeV0Kernel<T>
            <<<gridFor(pairs, blockSize),
               blockSize, 0, stream>>>(
                q, k, c, s, qo, ko,
                Hq, Hk, D, pairs
            );

        return;
    }

    const bool aligned =
        v3::isAligned16(q) &&
        v3::isAligned16(k) &&
        v3::isAligned16(c) &&
        v3::isAligned16(s) &&
        v3::isAligned16(qo) &&
        v3::isAligned16(ko);

    // 保留原有 V1 回退条件
    if (
        !aligned ||
        (
            Q.dtype() == DType::FP16 &&
            D == 64 &&
            tokens <= 128
        )
    ) {
        constexpr int blockSize = 256;

        v1::launchRopeV1<T>(
            q, k, c, s, qo, ko,
            D, pairs,
            gridFor(pairs, blockSize),
            dim3(blockSize),
            stream
        );

        return;
    }

    // 保留原 RoPE Final 的 V3 参数配置
    int blockSize = 256;

    if (Q.dtype() == DType::FP16) {
        if (D == 64) {
            blockSize =
                tokens <= 192 ? 64 : 32;
        } else {
            if (tokens <= 160) {
                blockSize = 32;
            } else if (tokens <= 224) {
                blockSize = 128;
            } else if (tokens <= 512) {
                blockSize = 256;
            } else if (tokens <= 1536) {
                blockSize = 32;
            } else {
                blockSize = 256;
            }
        }
    }

    constexpr int VEC = sizeof(V) / sizeof(T);

    const int64_t groups = pairs / VEC;

    v3::launchRopeV3<T, V>(
        q, k, c, s, qo, ko,
        D, groups,
        gridFor(groups, blockSize),
        dim3(blockSize),
        stream
    );
}

}  // namespace

void rope(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& Cos,
    const Tensor& Sin,
    Tensor& QOut,
    Tensor& KOut,
    const CudaContext& context
) {
    const Tensor* tensors[] = {
        &Q, &K, &Cos, &Sin, &QOut, &KOut
    };

    for (const Tensor* tensor : tensors) {
        detail::checkTensor(*tensor, context);

        require(
            tensor->dtype() == Q.dtype(),
            "RoPE dtype mismatch"
        );
    }

    require(
        Q.shape().size() == 3 &&
        K.shape().size() == 3,
        "RoPE requires THD layout"
    );

    const int64_t T = Q.shape()[0];
    const int64_t D = Q.shape()[2];

    require(
        K.shape()[0] == T &&
        K.shape()[2] == D,
        "RoPE Q/K shape mismatch"
    );

    require(
        Q.shape()[1] > 0 &&
        K.shape()[1] > 0 &&
        D > 0 && D % 2 == 0,
        "Invalid RoPE head dimensions"
    );

    require(
        Cos.shape().size() == 2 &&
        Cos.shape()[0] == T &&
        Cos.shape()[1] == D / 2 &&
        Sin.shape() == Cos.shape(),
        "Invalid RoPE coefficient shape"
    );

    require(
        QOut.shape() == Q.shape() &&
        KOut.shape() == K.shape(),
        "RoPE output shape mismatch"
    );

    // 当前接口不支持原地旋转
    for (int i = 0; i < 4; ++i) {
        require(
            &QOut != tensors[i] &&
            &KOut != tensors[i],
            "RoPE output alias is not supported"
        );
    }

    require(
        &QOut != &KOut,
        "RoPE outputs must be independent"
    );

    if (T == 0) {
        return;
    }

    ScopedCudaDevice guard(
        context.device().index()
    );

    if (Q.dtype() == DType::FP16) {
        dispatchRope<__half, uint4>(
            Q, K, Cos, Sin,
            QOut, KOut,
            context.stream()
        );
    } else {
        dispatchRope<float, float4>(
            Q, K, Cos, Sin,
            QOut, KOut,
            context.stream()
        );
    }

    CUDA_CHECK(cudaGetLastError());
}

}  // namespace minillm::ops
