#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>

#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cublas_v2.h>

#include <cstdint>
#include <limits>

namespace {

constexpr int HEAD_DIM = 64;

constexpr int BLOCK_SIZE = 256;

constexpr float SOFTMAX_SCALE = 0.125f;


// ============================================================
// 1. Softmax Kernel
// ============================================================
//
// Score:       [B, HQ, 1, S]，FP32
// Probability: [B, HQ, 1, S]，FP16
//
// 每个 Block 负责一个 Query Head
//
// ============================================================

__global__
void decodeAttentionV0SoftmaxKernel(
    const float* __restrict__ score,
    __half* __restrict__ probability,
    int seqLen
) {
    const int tid = threadIdx.x;

    // 将 Batch 和 Query Head 合并为一个行编号

    const int row = blockIdx.x;

    const int64_t rowOffset =
        static_cast<int64_t>(row) * seqLen;

    const float* scorePtr =
        score + rowOffset;

    __half* probabilityPtr =
        probability + rowOffset;

    __shared__ float sReduce[BLOCK_SIZE];


    // --------------------------------------------------------
    // 1.1 每个线程计算局部最大值
    // --------------------------------------------------------

    float localMax = -CUDART_INF_F;

    for (
        int64_t i = tid;
        i < seqLen;
        i += BLOCK_SIZE
    ) {
        localMax = fmaxf(
            localMax,
            scorePtr[i]
        );
    }

    sReduce[tid] = localMax;

    __syncthreads();


    // --------------------------------------------------------
    // 1.2 Block 级最大值归约
    // --------------------------------------------------------

    for (
        int offset = BLOCK_SIZE / 2;
        offset > 0;
        offset /= 2
    ) {
        if (tid < offset) {

            sReduce[tid] = fmaxf(
                sReduce[tid],
                sReduce[tid + offset]
            );
        }

        __syncthreads();
    }

    const float rowMax = sReduce[0];

    // 保证所有线程完成 rowMax 的读取
    // 然后才能复用 sReduce

    __syncthreads();


    // --------------------------------------------------------
    // 1.3 每个线程计算局部指数和
    // --------------------------------------------------------

    float localSum = 0.0f;

    for (
        int64_t i = tid;
        i < seqLen;
        i += BLOCK_SIZE
    ) {
        localSum += expf(
            scorePtr[i] - rowMax
        );
    }

    sReduce[tid] = localSum;

    __syncthreads();


    // --------------------------------------------------------
    // 1.4 Block 级求和归约
    // --------------------------------------------------------

    for (
        int offset = BLOCK_SIZE / 2;
        offset > 0;
        offset /= 2
    ) {
        if (tid < offset) {

            sReduce[tid] +=
                sReduce[tid + offset];
        }

        __syncthreads();
    }

    const float invSum =
        1.0f / sReduce[0];


    // --------------------------------------------------------
    // 1.5 计算并写回 Probability
    // --------------------------------------------------------

    for (
        int64_t i = tid;
        i < seqLen;
        i += BLOCK_SIZE
    ) {
        const float value =
            expf(scorePtr[i] - rowMax) *
            invSum;

        probabilityPtr[i] =
            __float2half_rn(value);
    }
}

}  // namespace


// ============================================================
// 2. PyTorch C++ 接口
// ============================================================
//
// Q: [B, HQ,  1, D]
// K: [B, HKV, S, D]
// V: [B, HKV, S, D]
//
// O: [B, HQ,  1, D]
//
// ============================================================

at::Tensor decodeAttentionV0(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V
) {
    // --------------------------------------------------------
    // 2.1 输入检查
    // --------------------------------------------------------

    TORCH_CHECK(
        Q.is_cuda() &&
        K.is_cuda() &&
        V.is_cuda(),
        "Q, K and V must be CUDA tensors"
    );

    TORCH_CHECK(
        Q.device() == K.device() &&
        Q.device() == V.device(),
        "Q, K and V must be on the same CUDA device"
    );

    TORCH_CHECK(
        Q.scalar_type() == at::kHalf &&
        K.scalar_type() == at::kHalf &&
        V.scalar_type() == at::kHalf,
        "Q, K and V must have FP16 dtype"
    );

    TORCH_CHECK(
        Q.dim() == 4 &&
        K.dim() == 4 &&
        V.dim() == 4,
        "Q, K and V must be 4-dimensional tensors"
    );

    TORCH_CHECK(
        Q.is_contiguous() &&
        K.is_contiguous() &&
        V.is_contiguous(),
        "Q, K and V must be contiguous"
    );

    TORCH_CHECK(
        Q.size(0) == K.size(0) &&
        Q.size(0) == V.size(0),
        "Batch sizes must match"
    );

    TORCH_CHECK(
        K.sizes() == V.sizes(),
        "K and V must have identical shapes"
    );

    TORCH_CHECK(
        Q.size(2) == 1,
        "Decode Attention requires Q sequence length 1"
    );

    TORCH_CHECK(
        Q.size(3) == HEAD_DIM &&
        K.size(3) == HEAD_DIM &&
        V.size(3) == HEAD_DIM,
        "Head dimension must be 64"
    );

    const int64_t batchSize64 = Q.size(0);

    const int64_t numQHeads64 = Q.size(1);

    const int64_t numKVHeads64 = K.size(1);

    const int64_t seqLen64 = K.size(2);

    TORCH_CHECK(
        batchSize64 > 0 &&
        numQHeads64 > 0 &&
        numKVHeads64 > 0 &&
        seqLen64 > 0,
        "Tensor dimensions must be positive"
    );

    TORCH_CHECK(
        numQHeads64 % numKVHeads64 == 0,
        "Number of Q heads must be divisible by KV heads"
    );

    constexpr int64_t MAX_INT =
        std::numeric_limits<int>::max();

    TORCH_CHECK(
        batchSize64 <= MAX_INT &&
        numQHeads64 <= MAX_INT &&
        numKVHeads64 <= MAX_INT &&
        seqLen64 <= MAX_INT,
        "Tensor dimensions exceed supported limits"
    );

    TORCH_CHECK(
        batchSize64 <= MAX_INT / numQHeads64,
        "Batch and head count exceed supported limits"
    );


    // --------------------------------------------------------
    // 2.2 获取张量参数
    // --------------------------------------------------------

    const int batchSize =
        static_cast<int>(batchSize64);

    const int numQHeads =
        static_cast<int>(numQHeads64);

    const int numKVHeads =
        static_cast<int>(numKVHeads64);

    const int seqLen =
        static_cast<int>(seqLen64);

    const int gqaGroupSize =
        numQHeads / numKVHeads;

    // 每个 Batch 中的每个 KV Head
    // 对应一组独立的 GEMM

    const int batchCount =
        batchSize * numKVHeads;

    const int softmaxRows =
        batchSize * numQHeads;


    // --------------------------------------------------------
    // 2.3 CUDA Device、Stream 和 cuBLAS Handle
    // --------------------------------------------------------

    const c10::cuda::CUDAGuard deviceGuard(
        Q.device()
    );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            Q.get_device()
        ).stream();

    // 复用 PyTorch 管理的 cuBLAS Handle
    // 不在每次算子调用时创建和销毁 Handle

    cublasHandle_t handle =
        at::cuda::getCurrentCUDABlasHandle();

    // 本次 cuBLAS 的 alpha、beta 为 CPU 标量

    cublasPointerMode_t pointerMode;

    TORCH_CUDABLAS_CHECK(
        cublasGetPointerMode(
            handle,
            &pointerMode
        )
    );

    TORCH_CHECK(
        pointerMode == CUBLAS_POINTER_MODE_HOST,
        "cuBLAS host pointer mode is required"
    );


    // --------------------------------------------------------
    // 2.4 创建中间张量和输出张量
    // --------------------------------------------------------

    // Score: FP32
    // [B, HQ, 1, S]

    at::Tensor score = at::empty(
        {
            batchSize,
            numQHeads,
            1,
            seqLen
        },
        Q.options().dtype(at::kFloat)
    );

    // Probability: FP16
    // [B, HQ, 1, S]

    at::Tensor probability = at::empty(
        {
            batchSize,
            numQHeads,
            1,
            seqLen
        },
        Q.options()
    );

    // Output: FP16
    // [B, HQ, 1, D]

    at::Tensor output = at::empty(
        Q.sizes(),
        Q.options()
    );


    // --------------------------------------------------------
    // 2.5 获取数据指针
    // --------------------------------------------------------

    const __half* qPtr =
        reinterpret_cast<const __half*>(
            Q.data_ptr<c10::Half>()
        );

    const __half* kPtr =
        reinterpret_cast<const __half*>(
            K.data_ptr<c10::Half>()
        );

    const __half* vPtr =
        reinterpret_cast<const __half*>(
            V.data_ptr<c10::Half>()
        );

    float* scorePtr =
        score.data_ptr<float>();

    __half* probabilityPtr =
        reinterpret_cast<__half*>(
            probability.data_ptr<c10::Half>()
        );

    __half* outputPtr =
        reinterpret_cast<__half*>(
            output.data_ptr<c10::Half>()
        );


    // --------------------------------------------------------
    // 2.6 计算 Strided Batched GEMM 步长
    // --------------------------------------------------------

    // 每个 GQA Group 对应：
    //
    // Q:     [G, D]
    // K:     [S, D]
    // V:     [S, D]
    // Score: [G, S]
    // P:     [G, S]
    // O:     [G, D]

    const int64_t strideQ =
        static_cast<int64_t>(gqaGroupSize) *
        HEAD_DIM;

    const int64_t strideKV =
        static_cast<int64_t>(seqLen) *
        HEAD_DIM;

    const int64_t strideScore =
        static_cast<int64_t>(gqaGroupSize) *
        seqLen;

    const int64_t strideProbability =
        strideScore;

    const int64_t strideOutput =
        strideQ;


    // ========================================================
    // 3. 第一次 cuBLAS：QK^T
    // ========================================================
    //
    // Row-major:
    //
    // Q     [G, D]
    // K^T   [D, S]
    // Score [G, S]
    //
    // cuBLAS Column-major:
    //
    // Score^T = K * Q^T
    //
    // [S, G] = [S, D] * [D, G]
    //
    // Scale = 1 / sqrt(D)
    //
    // ========================================================

    const float alphaQK = SOFTMAX_SCALE;

    const float beta = 0.0f;

    TORCH_CUDABLAS_CHECK(
        cublasGemmStridedBatchedEx(
            handle,

            CUBLAS_OP_T,
            CUBLAS_OP_N,

            seqLen,
            gqaGroupSize,
            HEAD_DIM,

            &alphaQK,

            kPtr,
            CUDA_R_16F,
            HEAD_DIM,
            strideKV,

            qPtr,
            CUDA_R_16F,
            HEAD_DIM,
            strideQ,

            &beta,

            scorePtr,
            CUDA_R_32F,
            seqLen,
            strideScore,

            batchCount,

            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        )
    );


    // ========================================================
    // 4. 独立 Softmax Kernel
    // ========================================================

    decodeAttentionV0SoftmaxKernel<<<
        softmaxRows,
        BLOCK_SIZE,
        0,
        stream
    >>>(
        scorePtr,
        probabilityPtr,
        seqLen
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();


    // ========================================================
    // 5. 第二次 cuBLAS：PV
    // ========================================================
    //
    // Row-major:
    //
    // P [G, S]
    // V [S, D]
    // O [G, D]
    //
    // cuBLAS Column-major:
    //
    // O^T = V^T * P^T
    //
    // [D, G] = [D, S] * [S, G]
    //
    // ========================================================

    const float alphaPV = 1.0f;

    TORCH_CUDABLAS_CHECK(
        cublasGemmStridedBatchedEx(
            handle,

            CUBLAS_OP_N,
            CUBLAS_OP_N,

            HEAD_DIM,
            gqaGroupSize,
            seqLen,

            &alphaPV,

            vPtr,
            CUDA_R_16F,
            HEAD_DIM,
            strideKV,

            probabilityPtr,
            CUDA_R_16F,
            seqLen,
            strideProbability,

            &beta,

            outputPtr,
            CUDA_R_16F,
            HEAD_DIM,
            strideOutput,

            batchCount,

            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        )
    );

    return output;
}