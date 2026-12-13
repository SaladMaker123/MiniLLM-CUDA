#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <cmath>
#include <limits>

namespace
{

constexpr int HEAD_DIM = 64;
constexpr int BLOCK_SIZE = 128;
constexpr int KV_TILE = 64;
constexpr int WARP_SIZE = 32;

constexpr int GROUP_SIZE_QK = 8;
constexpr int ELEMENTS_PER_THREAD = 8;

constexpr int NUM_GROUPS = BLOCK_SIZE / GROUP_SIZE_QK;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

// V3 新增参数
constexpr int SPLIT_KV = 16;
constexpr int REDUCE_BLOCK_SIZE = HEAD_DIM;

static_assert(HEAD_DIM == GROUP_SIZE_QK * ELEMENTS_PER_THREAD);
static_assert(BLOCK_SIZE % WARP_SIZE == 0);
static_assert(WARP_SIZE % GROUP_SIZE_QK == 0);
static_assert(KV_TILE % NUM_GROUPS == 0);
static_assert(KV_TILE <= BLOCK_SIZE);
static_assert(HEAD_DIM <= BLOCK_SIZE);

// ============================================================
// 辅助函数1：将32-bit数据拆分为两个FP16，并转换为FP32
// ============================================================

__device__ __forceinline__ void unpackHalfPair(
    uint32_t packed,
    float& low,
    float& high
)
{
    const unsigned short lowBits =
        static_cast<unsigned short>(packed);

    const unsigned short highBits =
        static_cast<unsigned short>(packed >> 16);

    low = __half2float(__ushort_as_half(lowBits));
    high = __half2float(__ushort_as_half(highBits));
}

// ============================================================
// 辅助函数2：8线程 Group 内求和归约
// ============================================================

__device__ __forceinline__ float groupReduceSum(
    float value
)
{
    for (int stride = GROUP_SIZE_QK / 2;
         stride > 0;
         stride /= 2)
    {
        value += __shfl_down_sync(
            0xffffffff,
            value,
            stride,
            GROUP_SIZE_QK
        );
    }

    return value;
}

// ============================================================
// 辅助函数3：Warp 内最大值归约
// ============================================================

__device__ __forceinline__ float warpReduceMax(
    float value
)
{
    for (int stride = WARP_SIZE / 2;
         stride > 0;
         stride /= 2)
    {
        value = fmaxf(
            value,
            __shfl_down_sync(
                0xffffffff,
                value,
                stride
            )
        );
    }

    return value;
}

// ============================================================
// 辅助函数4：Warp 内求和归约
// ============================================================

__device__ __forceinline__ float warpReduceSum(
    float value
)
{
    for (int stride = WARP_SIZE / 2;
         stride > 0;
         stride /= 2)
    {
        value += __shfl_down_sync(
            0xffffffff,
            value,
            stride
        );
    }

    return value;
}

// ============================================================
// 辅助函数5：Block 级最大值归约
// ============================================================

__device__ __forceinline__ float blockReduceMax(
    float value,
    float* sWarpReduce
)
{
    const int tid = threadIdx.x;
    const int warpId = tid / WARP_SIZE;
    const int laneId = tid % WARP_SIZE;

    value = warpReduceMax(value);

    if (laneId == 0)
    {
        sWarpReduce[warpId] = value;
    }

    __syncthreads();

    float result = -CUDART_INF_F;

    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w)
    {
        result = fmaxf(result, sWarpReduce[w]);
    }

    __syncthreads();

    return result;
}

// ============================================================
// 辅助函数6：Block 级求和归约
// ============================================================

__device__ __forceinline__ float blockReduceSum(
    float value,
    float* sWarpReduce
)
{
    const int tid = threadIdx.x;
    const int warpId = tid / WARP_SIZE;
    const int laneId = tid % WARP_SIZE;

    value = warpReduceSum(value);

    if (laneId == 0)
    {
        sWarpReduce[warpId] = value;
    }

    __syncthreads();

    float result = 0.0f;

    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w)
    {
        result += sWarpReduce[w];
    }

    __syncthreads();

    return result;
}

// ============================================================
// Kernel 1：Split-KV 局部 Attention 计算
// ============================================================

__global__ void decodeAttentionV3Kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    float* __restrict__ partialM,
    float* __restrict__ partialL,
    float* __restrict__ partialAcc,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S,
    int64_t GROUP_SIZE,
    float scale
)
{
    __shared__ float sQ[HEAD_DIM];
    __shared__ float sWeight[KV_TILE];
    __shared__ float sReduce[KV_TILE];
    __shared__ float sWarpReduce[NUM_WARPS];

    // --------------------------------------------------------
    // 第1步：Block、Batch、Head 与 Split 映射
    // --------------------------------------------------------

    const int tid = threadIdx.x;
    const int64_t blockId = blockIdx.x;

    // 当前 Block 所属的 Batch 索引
    const int64_t batch =
        blockId / (H_Q * SPLIT_KV);

    // 当前 Batch 内部的 Q Head 索引
    const int64_t qHead =
        (blockId / SPLIT_KV) % H_Q;

    // 当前 Q Head 内部的 KV 分段索引
    const int64_t splitId =
        blockId % SPLIT_KV;

    // 当前 Batch 内部的 KV Head 索引
    const int64_t kvHead =
        qHead / GROUP_SIZE;

    // --------------------------------------------------------
    // 第2步：计算当前 Block 负责的 KV 行范围
    // --------------------------------------------------------

    const int64_t splitSize =
        (S + SPLIT_KV - 1) / SPLIT_KV;

    const int64_t kvStart =
        splitId * splitSize;

    const int64_t kvEnd =
        (kvStart + splitSize < S)
        ? kvStart + splitSize
        : S;

    // --------------------------------------------------------
    // 第3步：计算线程组映射
    // --------------------------------------------------------

    const int groupId = tid / GROUP_SIZE_QK;
    const int groupLane = tid % GROUP_SIZE_QK;

    const int dStart =
        groupLane * ELEMENTS_PER_THREAD;

    // --------------------------------------------------------
    // 第4步：计算全局内存偏移量
    // --------------------------------------------------------

    const int64_t qOffset =
        (batch * H_Q + qHead) * HEAD_DIM;

    const int64_t kvOffset =
        (batch * H_KV + kvHead) * S * HEAD_DIM;

    // --------------------------------------------------------
    // 第5步：加载当前 Q Head 的完整 Q 行
    // --------------------------------------------------------

    if (tid < HEAD_DIM)
    {
        sQ[tid] = __half2float(Q[qOffset + tid]);
    }

    __syncthreads();

    // --------------------------------------------------------
    // 第6步：检查 K 地址对齐
    // --------------------------------------------------------

    const bool alignedK =
        reinterpret_cast<std::uintptr_t>(K) % 16 == 0;

    // --------------------------------------------------------
    // 第7步：初始化局部 Online Softmax 状态
    // --------------------------------------------------------

    float m = -CUDART_INF_F;
    float l = 0.0f;
    float acc = 0.0f;

    // ========================================================
    // 第8步：遍历当前 Block 负责的 KV Tile
    // ========================================================

    for (int64_t tileStart = kvStart;
         tileStart < kvEnd;
         tileStart += KV_TILE)
    {
        const int validCount =
            (kvEnd - tileStart < KV_TILE)
            ? static_cast<int>(kvEnd - tileStart)
            : KV_TILE;

        // ----------------------------------------------------
        // 第8.1步：8线程协作计算 QK 点积
        // ----------------------------------------------------

        for (int row = groupId;
             row < KV_TILE;
             row += NUM_GROUPS)
        {
            const int64_t kvRow =
                tileStart + row;

            float dot = 0.0f;

            if (kvRow < kvEnd)
            {
                const int64_t kOffset =
                    kvOffset +
                    kvRow * HEAD_DIM +
                    dStart;

                float kValues[ELEMENTS_PER_THREAD];

                // 128-bit向量化加载
                if (alignedK)
                {
                    const uint4 packedK =
                        *reinterpret_cast<const uint4*>(
                            K + kOffset
                        );

                    unpackHalfPair(
                        packedK.x,
                        kValues[0],
                        kValues[1]
                    );

                    unpackHalfPair(
                        packedK.y,
                        kValues[2],
                        kValues[3]
                    );

                    unpackHalfPair(
                        packedK.z,
                        kValues[4],
                        kValues[5]
                    );

                    unpackHalfPair(
                        packedK.w,
                        kValues[6],
                        kValues[7]
                    );
                }
                else
                {
                    #pragma unroll
                    for (int i = 0;
                         i < ELEMENTS_PER_THREAD;
                         ++i)
                    {
                        kValues[i] =
                            __half2float(K[kOffset + i]);
                    }
                }

                // 每个线程计算8个元素的局部点积
                #pragma unroll
                for (int i = 0;
                     i < ELEMENTS_PER_THREAD;
                     ++i)
                {
                    const float q = sQ[dStart + i];
                    const float k = kValues[i];

                    dot = fmaf(q, k, dot);
                }
            }

            // Group 内求和归约
            dot = groupReduceSum(dot);

            // 保存完整 Score
            if (groupLane == 0)
            {
                sReduce[row] =
                    (kvRow < kvEnd)
                    ? dot * scale
                    : -CUDART_INF_F;
            }
        }

        __syncthreads();

        // ----------------------------------------------------
        // 第8.2步：重新分配 Score
        // ----------------------------------------------------

        float score = -CUDART_INF_F;

        if (tid < KV_TILE)
        {
            score = sReduce[tid];
        }

        // ----------------------------------------------------
        // 第8.3步：计算当前 Tile 的最大值
        // ----------------------------------------------------

        const float tileMax =
            blockReduceMax(score, sWarpReduce);

        // ----------------------------------------------------
        // 第8.4步：更新局部历史最大值
        // ----------------------------------------------------

        const float mNew = fmaxf(m, tileMax);

        const float alpha = expf(m - mNew);

        // ----------------------------------------------------
        // 第8.5步：计算指数权重
        // ----------------------------------------------------

        float weight = 0.0f;

        if (tid < validCount)
        {
            weight = expf(score - mNew);
        }

        if (tid < KV_TILE)
        {
            sWeight[tid] = weight;
        }

        // ----------------------------------------------------
        // 第8.6步：计算当前 Tile 的指数和
        // ----------------------------------------------------

        const float tileSum =
            blockReduceSum(weight, sWarpReduce);

        // ----------------------------------------------------
        // 第8.7步：更新局部历史指数和
        // ----------------------------------------------------

        l = alpha * l + tileSum;

        // ----------------------------------------------------
        // 第8.8步：修正历史结果并计算 PV
        // ----------------------------------------------------

        if (tid < HEAD_DIM)
        {
            acc *= alpha;

            for (int j = 0; j < validCount; ++j)
            {
                const int64_t vRow =
                    tileStart + j;

                const int64_t vOffset =
                    kvOffset +
                    vRow * HEAD_DIM +
                    tid;

                const float value =
                    __half2float(V[vOffset]);

                acc = fmaf(sWeight[j], value, acc);
            }
        }

        // ----------------------------------------------------
        // 第8.9步：更新历史最大值
        // ----------------------------------------------------

        m = mNew;

        __syncthreads();
    }

    // ========================================================
    // 第9步：将当前 Block 的局部结果写入全局内存
    // ========================================================

    // 每个 Block 只保存一个 m 和一个 l
    if (tid == 0)
    {
        partialM[blockId] = m;
        partialL[blockId] = l;
    }

    // 每个 Block 保存64个局部 acc 元素
    if (tid < HEAD_DIM)
    {
        const int64_t partialOffset =
            blockId * HEAD_DIM + tid;

        partialAcc[partialOffset] = acc;
    }
}

// ============================================================
// Kernel 2：Split-KV 局部结果合并
// ============================================================

__global__ void decodeAttentionV3ReduceKernel(
    const float* __restrict__ partialM,
    const float* __restrict__ partialL,
    const float* __restrict__ partialAcc,
    __half* __restrict__ O
)
{
    // --------------------------------------------------------
    // 第1步：确定当前 Q Head 与线程索引
    // --------------------------------------------------------

    const int tid = threadIdx.x;

    // 全局 Q Head 索引
    const int64_t blockId = blockIdx.x;

    // 当前 Q Head 对应的第一个局部结果索引
    const int64_t partialBase =
        blockId * SPLIT_KV;

    // 当前 Q Head 的输出起始位置
    const int64_t oOffset =
        blockId * HEAD_DIM;

    // --------------------------------------------------------
    // 第2步：初始化最终合并状态
    // --------------------------------------------------------

    float m = -CUDART_INF_F;
    float l = 0.0f;
    float acc = 0.0f;

    // --------------------------------------------------------
    // 第3步：寻找16个分段中的全局最大值
    // --------------------------------------------------------

    #pragma unroll
    for (int i = 0; i < SPLIT_KV; ++i)
    {
        const int64_t partialId =
            partialBase + i;

        m = fmaxf(m, partialM[partialId]);
    }

    // --------------------------------------------------------
    // 第4步：修正并合并16份局部结果
    // --------------------------------------------------------

    #pragma unroll
    for (int i = 0; i < SPLIT_KV; ++i)
    {
        const int64_t partialId =
            partialBase + i;

        const float localL =
            partialL[partialId];

        // 跳过没有有效 KV 行的分段
        if (localL == 0.0f)
        {
            continue;
        }

        const float localM =
            partialM[partialId];

        const float alpha =
            expf(localM - m);

        const int64_t partialOffset =
            partialId * HEAD_DIM + tid;

        const float localAcc =
            partialAcc[partialOffset];

        // 修正并合并指数和
        l = fmaf(alpha, localL, l);

        // 修正并合并加权累加结果
        acc = fmaf(alpha, localAcc, acc);
    }

    // --------------------------------------------------------
    // 第5步：最终归一化并写回输出
    // --------------------------------------------------------

    O[oOffset + tid] =
        __float2half_rn(acc / l);
}

} // namespace

// ============================================================
// Host 接口
// ============================================================

at::Tensor decodeAttentionV3(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V
)
{
    // --------------------------------------------------------
    // 第1步：检查输入 Tensor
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
        "Q, K and V must be 4-dimensional"
    );

    TORCH_CHECK(
        Q.is_contiguous() &&
        K.is_contiguous() &&
        V.is_contiguous(),
        "Q, K and V must be contiguous"
    );

    // --------------------------------------------------------
    // 第2步：获取矩阵维度
    // --------------------------------------------------------

    const int64_t B = Q.size(0);
    const int64_t H_Q = Q.size(1);
    const int64_t H_KV = K.size(1);
    const int64_t S = K.size(2);
    const int64_t D = Q.size(3);

    // --------------------------------------------------------
    // 第3步：检查矩阵维度
    // --------------------------------------------------------

    TORCH_CHECK(
        B > 0 &&
        H_Q > 0 &&
        H_KV > 0 &&
        S > 0 &&
        D > 0,
        "Tensor dimensions must be positive"
    );

    TORCH_CHECK(
        Q.size(0) == K.size(0) &&
        Q.size(0) == V.size(0),
        "Batch sizes must match"
    );

    TORCH_CHECK(
        Q.size(2) == 1,
        "Decode Q must have sequence length 1"
    );

    TORCH_CHECK(
        K.sizes() == V.sizes(),
        "K and V must have identical shapes"
    );

    TORCH_CHECK(
        D == HEAD_DIM &&
        K.size(3) == HEAD_DIM &&
        V.size(3) == HEAD_DIM,
        "Head dimension must be 64"
    );

    TORCH_CHECK(
        H_Q % H_KV == 0,
        "Q heads must be divisible by KV heads"
    );

    TORCH_CHECK(
        B <= std::numeric_limits<int>::max() &&
        H_Q <= std::numeric_limits<int>::max() &&
        H_KV <= std::numeric_limits<int>::max() &&
        S <= std::numeric_limits<int>::max(),
        "Tensor dimensions exceed supported range"
    );

    TORCH_CHECK(
        B <= std::numeric_limits<int>::max()
             / H_Q / SPLIT_KV,
        "Grid size exceeds supported range"
    );

    // --------------------------------------------------------
    // 第4步：计算 GQA Group Size
    // --------------------------------------------------------

    const int64_t GROUP_SIZE = H_Q / H_KV;

    // --------------------------------------------------------
    // 第5步：设置 CUDA Device 和 Stream
    // --------------------------------------------------------

    const c10::cuda::CUDAGuard deviceGuard(Q.device());

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            Q.get_device()
        ).stream();

    // --------------------------------------------------------
    // 第6步：创建输出及中间结果 Tensor
    // --------------------------------------------------------

    at::Tensor O = at::empty_like(Q);

    const auto partialOptions =
        Q.options().dtype(at::kFloat);

    // [B, H_Q, SPLIT_KV]
    at::Tensor partialM = at::empty(
        {B, H_Q, SPLIT_KV},
        partialOptions
    );

    // [B, H_Q, SPLIT_KV]
    at::Tensor partialL = at::empty(
        {B, H_Q, SPLIT_KV},
        partialOptions
    );

    // [B, H_Q, SPLIT_KV, HEAD_DIM]
    at::Tensor partialAcc = at::empty(
        {B, H_Q, SPLIT_KV, HEAD_DIM},
        partialOptions
    );

    // --------------------------------------------------------
    // 第7步：获取设备指针
    // --------------------------------------------------------

    const __half* QPtr =
        reinterpret_cast<const __half*>(
            Q.data_ptr<at::Half>()
        );

    const __half* KPtr =
        reinterpret_cast<const __half*>(
            K.data_ptr<at::Half>()
        );

    const __half* VPtr =
        reinterpret_cast<const __half*>(
            V.data_ptr<at::Half>()
        );

    __half* OPtr =
        reinterpret_cast<__half*>(
            O.data_ptr<at::Half>()
        );

    float* partialMPtr =
        partialM.data_ptr<float>();

    float* partialLPtr =
        partialL.data_ptr<float>();

    float* partialAccPtr =
        partialAcc.data_ptr<float>();

    // --------------------------------------------------------
    // 第8步：计算 Scale
    // --------------------------------------------------------

    const float scale =
        1.0f / std::sqrt(static_cast<float>(D));

    // --------------------------------------------------------
    // 第9步：计算两个 Kernel 的 Grid
    // --------------------------------------------------------

    const int64_t gridSize =
        B * H_Q * SPLIT_KV;

    const int64_t reduceGridSize =
        B * H_Q;

    // --------------------------------------------------------
    // 第10步：启动 Kernel 1
    // --------------------------------------------------------

    decodeAttentionV3Kernel<<<
        static_cast<int>(gridSize),
        BLOCK_SIZE,
        0,
        stream
    >>>(
        QPtr,
        KPtr,
        VPtr,
        partialMPtr,
        partialLPtr,
        partialAccPtr,
        H_Q,
        H_KV,
        S,
        GROUP_SIZE,
        scale
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // --------------------------------------------------------
    // 第11步：启动 Kernel 2
    // --------------------------------------------------------

    decodeAttentionV3ReduceKernel<<<
        static_cast<int>(reduceGridSize),
        REDUCE_BLOCK_SIZE,
        0,
        stream
    >>>(
        partialMPtr,
        partialLPtr,
        partialAccPtr,
        OPtr
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return O;
}