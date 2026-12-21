#include "operator_utils.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <limits>

namespace minillm::ops {

namespace {

namespace v2 {

constexpr int HEAD_DIM = 64;
constexpr int BLOCK_SIZE = 128;
constexpr int KV_TILE = 64;
constexpr int WARP_SIZE = 32;

constexpr int GROUP_SIZE_QK = 8;
constexpr int ELEMENTS_PER_THREAD = 8;
constexpr int NUM_GROUPS = BLOCK_SIZE / GROUP_SIZE_QK;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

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
    const unsigned short lowBits = static_cast<unsigned short>(packed);
    const unsigned short highBits = static_cast<unsigned short>(packed >> 16);
    low = __half2float(__ushort_as_half(lowBits));
    high = __half2float(__ushort_as_half(highBits));
}
// ============================================================
// 辅助函数2：8线程 Group 内求和归约
// ============================================================
__device__ __forceinline__ float groupReduceSum(float value)
{
    for (int stride = GROUP_SIZE_QK / 2;stride > 0;stride /= 2)
    {
        value += __shfl_down_sync(0xffffffff,value,stride,GROUP_SIZE_QK);
    }
    return value;
}
// ============================================================
// 辅助函数3：Warp 内最大值归约
// ============================================================
__device__ __forceinline__ float warpReduceMax(float value)
{
    for (int stride = WARP_SIZE / 2;stride > 0;stride /= 2)
    {
        value = fmaxf(value,__shfl_down_sync(0xffffffff,value,stride));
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
    for (int stride = WARP_SIZE / 2;stride > 0;stride /= 2)
    {
        value += __shfl_down_sync(0xffffffff,value,stride);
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
    // 第一级：Warp 内最大值归约
    value = warpReduceMax(value);
    // 每个 Warp 的 Lane 0 保存归约结果
    if (laneId == 0)
    {
        sWarpReduce[warpId] = value;
    }
    __syncthreads();
    // 第二级：合并所有 Warp 的最大值
    float result = -CUDART_INF_F;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w)
    {
        result = fmaxf(result, sWarpReduce[w]);
    }
    // 保证所有线程完成读取后才能复用共享内存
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
    // 第一级：Warp 内求和归约
    value = warpReduceSum(value);
    // 每个 Warp 的 Lane 0 保存归约结果
    if (laneId == 0)
    {
        sWarpReduce[warpId] = value;
    }
    __syncthreads();
    // 第二级：合并所有 Warp 的求和结果
    float result = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w)
    {
        result += sWarpReduce[w];
    }
    __syncthreads();
    return result;
}
__global__ void decodeAttentionV2Kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ O,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S,
    int64_t kvCapacity,
    int64_t GROUP_SIZE,
    float scale
)
{
    __shared__ float sQ[HEAD_DIM];
    __shared__ float sWeight[KV_TILE];
    __shared__ float sReduce[KV_TILE];
    __shared__ float sWarpReduce[NUM_WARPS];
    // --------------------------------------------------------
    // 第1步：Block 与 GQA Head 映射
    // --------------------------------------------------------

    const int tid = threadIdx.x;
    const int64_t blockId = blockIdx.x;

    const int64_t qHead = blockId % H_Q;
    const int64_t batch = blockId / H_Q;
    const int64_t kvHead = qHead / GROUP_SIZE;
    // --------------------------------------------------------
    // 第2步：计算线程组映射
    // --------------------------------------------------------
    const int groupId = tid / GROUP_SIZE_QK;
    const int groupLane = tid % GROUP_SIZE_QK;
    const int dStart = groupLane * ELEMENTS_PER_THREAD;
    // --------------------------------------------------------
    // 第3步：计算全局内存偏移量
    // --------------------------------------------------------
    const int64_t qOffset = (batch * H_Q + qHead) * HEAD_DIM;
    const int64_t kvOffset = (batch * H_KV + kvHead) * kvCapacity * HEAD_DIM;
    // --------------------------------------------------------
    // 第4步：加载当前 Q 行
    // --------------------------------------------------------
    if (tid < HEAD_DIM)
    {
        sQ[tid] = __half2float(Q[qOffset + tid]);
    }
    __syncthreads();
    // --------------------------------------------------------
    // 第5步：检查 K 是否满足128-bit加载对齐要求
    // --------------------------------------------------------
    const bool alignedK = reinterpret_cast<std::uintptr_t>(K) % 16 == 0;
    // --------------------------------------------------------
    // 第6步：初始化 Online Softmax 状态
    // --------------------------------------------------------

    float m = -CUDART_INF_F;
    float l = 0.0f;
    float acc = 0.0f;
    const int64_t kvEnd = S;
    // ========================================================
    // 第7步：循环遍历所有 KV Tile
    // ========================================================
    for(int64_t tileStart = 0;tileStart < kvEnd;tileStart += KV_TILE)
    {
        const int validCount =(kvEnd - tileStart < KV_TILE) ? static_cast<int>(kvEnd - tileStart) : KV_TILE;
        for (int row = groupId;row < KV_TILE;row += NUM_GROUPS)
        {
            const int64_t kvRow = tileStart + row;
            float dot = 0.0f;
            if(kvRow < kvEnd)
            {
                const int64_t kOffset = kvOffset + kvRow * HEAD_DIM + dStart;
                float kValues[ELEMENTS_PER_THREAD];
                // --------------------------------------------
                // 128-bit向量化加载
                // --------------------------------------------
                if (alignedK)
                {
                    const uint4 packedK =*reinterpret_cast<const uint4*>(K + kOffset);
                    unpackHalfPair(packedK.x,kValues[0],kValues[1]);
                    unpackHalfPair(packedK.y,kValues[2],kValues[3]);
                    unpackHalfPair(packedK.z,kValues[4],kValues[5]);
                    unpackHalfPair(packedK.w,kValues[6],kValues[7]);
                }
                else
                {
                    // 非对齐输入使用标量加载
                    #pragma unroll
                    for (int i = 0;i < ELEMENTS_PER_THREAD;++i)
                    {
                        kValues[i] =__half2float(K[kOffset + i]);
                    }
                }
                // --------------------------------------------
                // 每个线程计算8个元素的局部点积
                // --------------------------------------------
                #pragma unroll
                for(int i = 0;i < ELEMENTS_PER_THREAD;++i)
                {
                    const float q = sQ[dStart + i];
                    const float k = kValues[i];
                    dot = fmaf(q, k, dot);
                }
            }
            // --------------------------------------------
            // 8线程 Group 内求和归约
            // 所有线程均参与 Shuffle
            // --------------------------------------------
            dot = groupReduceSum(dot);
            // 每个 Group 的第一个线程保存完整 Score
            if (groupLane == 0)
            {
                sReduce[row] = (kvRow < kvEnd) ? dot * scale : -CUDART_INF_F;
            }
        }
        // 保证当前 Tile 的64个 Score 全部写入
        __syncthreads();
        float score = -CUDART_INF_F;
        if (tid < KV_TILE)
        {
            score = sReduce[tid];
        }
        const float tileMax = blockReduceMax(score, sWarpReduce);
        const float mNew = fmaxf(m, tileMax);
        const float alpha = expf(m - mNew);
        float weight = 0.0f;
        if (tid < validCount)
        {
            weight = expf(score - mNew);
        }
        if (tid < KV_TILE)
        {
            sWeight[tid] = weight;
        }
        const float tileSum = blockReduceSum(weight, sWarpReduce);
        l = alpha * l + tileSum;
        if (tid < HEAD_DIM)
        {
            acc *= alpha;
            for (int j = 0; j < validCount; ++j)
            {
                const int64_t vRow = tileStart + j;
                const int64_t vOffset = kvOffset + vRow * HEAD_DIM + tid;
                const float value = __half2float(V[vOffset]);
                acc = fmaf(sWeight[j], value, acc);
            }
        }
        m = mNew;
        // 保证当前 Tile 计算完成后再复用共享内存
        __syncthreads();
    }
    // --------------------------------------------------------
    // 第8步：最终归一化并写回输出
    // --------------------------------------------------------
    if (tid < HEAD_DIM)
    {
        O[qOffset + tid] = __float2half_rn(acc / l);
    }
}
// ============================================================
// Host 接口
// ============================================================

} // namespace v2

namespace v3 {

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
    int64_t kvCapacity,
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
        (batch * H_KV + kvHead) * kvCapacity * HEAD_DIM;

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

} // namespace v3

namespace v6 {

constexpr int HEAD_DIM = 64;
constexpr int BLOCK_SIZE = 128;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

constexpr int KV_TILE = 64;
constexpr int SPLIT_KV = 64;

// Tensor Core MMA Tile
constexpr int MMA_M = 16;
constexpr int MMA_N = 8;
constexpr int MMA_K = 16;

// 一个 Block 最多处理8个 Q Head
constexpr int HEADS_PER_BLOCK = MMA_N;

// 每个 Warp 负责两个 Q Head 的 Softmax
constexpr int HEADS_PER_WARP =
    HEADS_PER_BLOCK / NUM_WARPS;

constexpr int NUM_K_STEPS = HEAD_DIM / MMA_K;

// 128-bit 向量化访存
constexpr int ELEMENTS_PER_VECTOR = 8;

constexpr int VECTORS_PER_ROW =
    HEAD_DIM / ELEMENTS_PER_VECTOR;

// Shared Memory Padding
constexpr int Q_STRIDE = HEAD_DIM + 8;
constexpr int K_STRIDE = HEAD_DIM + 8;
constexpr int V_STRIDE = HEAD_DIM + 8;

constexpr int SCORE_STRIDE = KV_TILE + 8;
constexpr int WEIGHT_STRIDE = KV_TILE + 8;

// 第二阶段使用256个线程并行合并局部结果
constexpr int REDUCE_BLOCK_SIZE = 256;

constexpr int REDUCE_GROUPS =
    REDUCE_BLOCK_SIZE / HEAD_DIM;

constexpr int REDUCE_WARPS =
    SPLIT_KV / WARP_SIZE;

static_assert(HEAD_DIM == 64);
static_assert(KV_TILE == NUM_WARPS * MMA_M);
static_assert(HEAD_DIM == NUM_WARPS * MMA_M);
static_assert(HEAD_DIM % MMA_K == 0);
static_assert(KV_TILE % MMA_K == 0);
static_assert(HEADS_PER_BLOCK % NUM_WARPS == 0);
static_assert(SPLIT_KV == 64);
static_assert(SPLIT_KV <= REDUCE_BLOCK_SIZE);
static_assert(REDUCE_BLOCK_SIZE % HEAD_DIM == 0);

static_assert(Q_STRIDE % ELEMENTS_PER_VECTOR == 0);
static_assert(K_STRIDE % ELEMENTS_PER_VECTOR == 0);
static_assert(V_STRIDE % ELEMENTS_PER_VECTOR == 0);

// ============================================================
// 辅助函数1：将两个FP16元素打包为一个32-bit寄存器
// ============================================================

__device__ __forceinline__ uint32_t packHalfPair(
    __half low,
    __half high
)
{
    const uint32_t lowBits =
        static_cast<uint32_t>(
            __half_as_ushort(low)
        );

    const uint32_t highBits =
        static_cast<uint32_t>(
            __half_as_ushort(high)
        );

    return lowBits | (highBits << 16);
}

// ============================================================
// 辅助函数2：读取两个连续的FP16元素
// ============================================================

__device__ __forceinline__ uint32_t loadHalfPair(
    const __half* ptr
)
{
    return *reinterpret_cast<const uint32_t*>(ptr);
}

// ============================================================
// 辅助函数3：128-bit向量化加载
// 支持非16字节对齐的输入地址
// ============================================================

__device__ __forceinline__ void loadVector8(
    const __half* src,
    __half* dst,
    bool aligned
)
{
    if (aligned)
    {
        const uint4 packed =
            *reinterpret_cast<const uint4*>(src);

        *reinterpret_cast<uint4*>(dst) = packed;
    }
    else
    {
        #pragma unroll
        for (int i = 0; i < ELEMENTS_PER_VECTOR; ++i)
        {
            dst[i] = src[i];
        }
    }
}

// ============================================================
// 辅助函数4：将8个FP16元素清零
// ============================================================

__device__ __forceinline__ void zeroVector8(
    __half* dst
)
{
    *reinterpret_cast<uint4*>(dst) =
        make_uint4(0, 0, 0, 0);
}

// ============================================================
// 辅助函数5：Tensor Core MMA
//
// A：16 × 16，Row Major
// B：16 × 8，Column Major
// C：16 × 8，FP32
//
// FP16输入，FP32累加
// ============================================================

__device__ __forceinline__ void mma16816(
    float* acc,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"

        : "+f"(acc[0]),
          "+f"(acc[1]),
          "+f"(acc[2]),
          "+f"(acc[3])

        : "r"(a0),
          "r"(a1),
          "r"(a2),
          "r"(a3),
          "r"(b0),
          "r"(b1)
    );
}

// ============================================================
// 辅助函数6：Warp 最大值归约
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
// 辅助函数7：Warp 求和归约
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
// Kernel 1：Tensor Core + GQA + Split-KV
// ============================================================

__global__ void decodeAttentionV6Kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    float* __restrict__ partialM,
    float* __restrict__ partialL,
    float* __restrict__ partialAcc,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S,
    int64_t kvCapacity,
    int64_t GROUP_SIZE,
    int64_t groupsPerKV,
    float scale
)
{
    // --------------------------------------------------------
    // Shared Memory
    // --------------------------------------------------------

    // 最多8个 Q Head，不足8个的位置补零
    __shared__ __align__(16)
        __half sQ[HEADS_PER_BLOCK][Q_STRIDE];

    // 所有 Q Head 共同使用 K、V
    __shared__ __align__(16)
        __half sK[KV_TILE][K_STRIDE];

    __shared__ __align__(16)
        __half sV[KV_TILE][V_STRIDE];

    // 每个 Q Head 独立保存 Score
    __shared__ float
        sScore[HEADS_PER_BLOCK][SCORE_STRIDE];

    // FP16 Weight，用于 Tensor Core PV
    __shared__ __align__(16)
        __half sWeight[HEADS_PER_BLOCK][WEIGHT_STRIDE];

    // 每个 Q Head 的历史结果缩放系数
    __shared__ float sAlpha[HEADS_PER_BLOCK];

    // --------------------------------------------------------
    // 第1步：Block 和 Split-KV 映射
    // --------------------------------------------------------

    const int tid = threadIdx.x;

    const int64_t blockId = blockIdx.x;

    const int64_t splitId =
        blockId % SPLIT_KV;

    const int64_t blockGroupId =
        blockId / SPLIT_KV;

    const int64_t headGroup =
        blockGroupId % groupsPerKV;

    const int64_t kvHead =
        (blockGroupId / groupsPerKV) % H_KV;

    const int64_t batch =
        blockGroupId / (H_KV * groupsPerKV);

    // 当前 Block 对应的第一个 Q Head
    const int64_t localQStart =
        headGroup * HEADS_PER_BLOCK;

    const int64_t qHeadStart =
        kvHead * GROUP_SIZE + localQStart;

    // 当前 Block 实际负责的有效 Q Head 数量
    const int64_t remainingHeads =
        GROUP_SIZE - localQStart;

    const int validHeads =
        (remainingHeads < HEADS_PER_BLOCK)
        ? static_cast<int>(remainingHeads)
        : HEADS_PER_BLOCK;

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
    // 第3步：Warp 和 MMA Fragment 映射
    // --------------------------------------------------------

    const int warpId =
        tid / WARP_SIZE;

    const int laneId =
        tid % WARP_SIZE;

    const int groupId =
        laneId / 4;

    const int groupLane =
        laneId % 4;

    // MMA Fragment 中的两个连续列
    const int colPair =
        groupLane * 2;

    // 当前 Warp 对应的16行
    const int warpRowStart =
        warpId * MMA_M;

    const int row0 =
        warpRowStart + groupId;

    const int row1 =
        row0 + 8;

    // MMA 输出矩阵中的两个 Q Head
    const int head0 = colPair;
    const int head1 = colPair + 1;

    // --------------------------------------------------------
    // 第4步：计算全局内存偏移量
    // --------------------------------------------------------

    const int64_t kvOffset =
        (batch * H_KV + kvHead) * kvCapacity * HEAD_DIM;

    // --------------------------------------------------------
    // 第5步：加载所有 Q Head
    // Qwen2.5-0.5B：前7个有效，第8个补零
    // --------------------------------------------------------

    for (int i = tid;
         i < HEADS_PER_BLOCK * HEAD_DIM;
         i += BLOCK_SIZE)
    {
        const int headSlot =
            i / HEAD_DIM;

        const int d =
            i % HEAD_DIM;

        if (headSlot < validHeads)
        {
            const int64_t qHead =
                qHeadStart + headSlot;

            const int64_t qOffset =
                (batch * H_Q + qHead) * HEAD_DIM;

            sQ[headSlot][d] =
                Q[qOffset + d];
        }
        else
        {
            sQ[headSlot][d] =
                __float2half_rn(0.0f);
        }
    }

    __syncthreads();

    // --------------------------------------------------------
    // 第6步：将 Q Fragment 提前加载到寄存器
    // 后续所有 KV Tile 复用这些寄存器
    // --------------------------------------------------------

    uint32_t qFragment[NUM_K_STEPS][2];

    #pragma unroll
    for (int step = 0;
         step < NUM_K_STEPS;
         ++step)
    {
        const int kStart =
            step * MMA_K;

        qFragment[step][0] =
            loadHalfPair(
                &sQ[groupId][kStart + colPair]
            );

        qFragment[step][1] =
            loadHalfPair(
                &sQ[groupId][kStart + colPair + 8]
            );
    }

    // --------------------------------------------------------
    // 第7步：检查 K、V 地址对齐
    // --------------------------------------------------------

    const bool alignedK =
        reinterpret_cast<std::uintptr_t>(K) % 16 == 0;

    const bool alignedV =
        reinterpret_cast<std::uintptr_t>(V) % 16 == 0;

    // --------------------------------------------------------
    // 第8步：初始化 Online Softmax 状态
    //
    // 每个 Warp 负责两个 Q Head 的 Softmax
    // --------------------------------------------------------

    float m[HEADS_PER_WARP];
    float l[HEADS_PER_WARP];

    #pragma unroll
    for (int i = 0;
         i < HEADS_PER_WARP;
         ++i)
    {
        m[i] = -CUDART_INF_F;
        l[i] = 0.0f;
    }

    // Tensor Core PV 的FP32累加寄存器
    float acc[4] = {
        0.0f,
        0.0f,
        0.0f,
        0.0f
    };

    // ========================================================
    // 第9步：遍历当前 Split 内的 KV Tile
    // ========================================================

    for (int64_t tileStart = kvStart;
         tileStart < kvEnd;
         tileStart += KV_TILE)
    {
        const int validCount =
            (kvEnd - tileStart < KV_TILE)
            ? static_cast<int>(kvEnd - tileStart)
            : KV_TILE;

        // ====================================================
        // 第9.1步：协作加载 K、V
        //
        // 所有 Q Head 共同复用这一份 KV Tile
        // ====================================================

        constexpr int VECTOR_COUNT =
            KV_TILE * VECTORS_PER_ROW;

        for (int vec = tid;
             vec < VECTOR_COUNT;
             vec += BLOCK_SIZE)
        {
            const int row =
                vec / VECTORS_PER_ROW;

            const int d =
                (vec % VECTORS_PER_ROW)
                * ELEMENTS_PER_VECTOR;

            if (row < validCount)
            {
                const int64_t globalOffset =
                    kvOffset +
                    (tileStart + row) * HEAD_DIM +
                    d;

                loadVector8(
                    K + globalOffset,
                    &sK[row][d],
                    alignedK
                );

                loadVector8(
                    V + globalOffset,
                    &sV[row][d],
                    alignedV
                );
            }
            else
            {
                // 不足64行的尾部补零
                zeroVector8(&sK[row][d]);
                zeroVector8(&sV[row][d]);
            }
        }

        __syncthreads();

        // ====================================================
        // 第9.2步：Tensor Core QK
        //
        // 计算 K × Q^T
        //
        // K：64 × 64
        // Q^T：64 × 8
        // Score^T：64 × 8
        //
        // 每个 Warp 负责16 × 8
        // ====================================================

        float scoreAcc[4] = {
            0.0f,
            0.0f,
            0.0f,
            0.0f
        };

        #pragma unroll
        for (int step = 0;
             step < NUM_K_STEPS;
             ++step)
        {
            const int kStart =
                step * MMA_K;

            // A Fragment：K
            const uint32_t a0 =
                loadHalfPair(
                    &sK[row0][kStart + colPair]
                );

            const uint32_t a1 =
                loadHalfPair(
                    &sK[row1][kStart + colPair]
                );

            const uint32_t a2 =
                loadHalfPair(
                    &sK[row0][kStart + colPair + 8]
                );

            const uint32_t a3 =
                loadHalfPair(
                    &sK[row1][kStart + colPair + 8]
                );

            // B Fragment：Q^T
            const uint32_t b0 =
                qFragment[step][0];

            const uint32_t b1 =
                qFragment[step][1];

            mma16816(
                scoreAcc,
                a0,
                a1,
                a2,
                a3,
                b0,
                b1
            );
        }

        // ====================================================
        // 第9.3步：将 Score 写入共享内存
        //
        // 恢复为 Head × KV 行的逻辑布局
        // ====================================================

        sScore[head0][row0] =
            (row0 < validCount)
            ? scoreAcc[0] * scale
            : -CUDART_INF_F;

        sScore[head1][row0] =
            (row0 < validCount)
            ? scoreAcc[1] * scale
            : -CUDART_INF_F;

        sScore[head0][row1] =
            (row1 < validCount)
            ? scoreAcc[2] * scale
            : -CUDART_INF_F;

        sScore[head1][row1] =
            (row1 < validCount)
            ? scoreAcc[3] * scale
            : -CUDART_INF_F;

        __syncthreads();

        // ====================================================
        // 第9.4步：Online Softmax
        //
        // 每个 Warp 独立处理两个 Q Head
        // 每个 Q Head 的 m、l 完全独立
        // ====================================================

        #pragma unroll
        for (int i = 0;
             i < HEADS_PER_WARP;
             ++i)
        {
            const int headSlot =
                warpId + i * NUM_WARPS;

            // 每个线程读取两个 Score
            const int scoreRow0 =
                laneId;

            const int scoreRow1 =
                laneId + WARP_SIZE;

            const float score0 =
                sScore[headSlot][scoreRow0];

            const float score1 =
                sScore[headSlot][scoreRow1];

            // 当前线程的局部最大值
            const float localMax =
                fmaxf(score0, score1);

            // 当前 Tile 的最大值
            float tileMax =
                warpReduceMax(localMax);

            tileMax = __shfl_sync(
                0xffffffff,
                tileMax,
                0
            );

            // 更新历史最大值
            const float mNew =
                fmaxf(m[i], tileMax);

            // 历史结果缩放系数
            const float alpha =
                expf(m[i] - mNew);

            // 计算当前 Tile 的指数权重
            float weight0 = 0.0f;
            float weight1 = 0.0f;

            if (scoreRow0 < validCount)
            {
                weight0 =
                    expf(score0 - mNew);
            }

            if (scoreRow1 < validCount)
            {
                weight1 =
                    expf(score1 - mNew);
            }

            // Weight 转换为FP16，用于 Tensor Core PV
            sWeight[headSlot][scoreRow0] =
                __float2half_rn(weight0);

            sWeight[headSlot][scoreRow1] =
                __float2half_rn(weight1);

            // 指数和保持FP32
            const float localSum =
                weight0 + weight1;

            float tileSum =
                warpReduceSum(localSum);

            tileSum = __shfl_sync(
                0xffffffff,
                tileSum,
                0
            );

            // 更新历史指数和
            l[i] =
                fmaf(alpha, l[i], tileSum);

            m[i] = mNew;

            // 保存历史累加结果缩放系数
            if (laneId == 0)
            {
                sAlpha[headSlot] = alpha;
            }
        }

        __syncthreads();

        // ====================================================
        // 第9.5步：缩放历史 PV 累加结果
        // ====================================================

        const float alpha0 =
            sAlpha[head0];

        const float alpha1 =
            sAlpha[head1];

        acc[0] *= alpha0;
        acc[1] *= alpha1;
        acc[2] *= alpha0;
        acc[3] *= alpha1;

        // ====================================================
        // 第9.6步：Tensor Core PV
        //
        // 计算 V^T × Weight^T
        //
        // V^T：64 × 64
        // Weight^T：64 × 8
        // Acc^T：64 × 8
        //
        // 每个 Warp 负责16 × 8
        // ====================================================

        const int d0 = row0;
        const int d1 = row1;

        #pragma unroll
        for (int step = 0;
             step < KV_TILE / MMA_K;
             ++step)
        {
            const int kStart =
                step * MMA_K;

            const int vRow0 =
                kStart + colPair;

            const int vRow1 =
                vRow0 + 8;

            // A Fragment：V^T
            const uint32_t a0 =
                packHalfPair(
                    sV[vRow0][d0],
                    sV[vRow0 + 1][d0]
                );

            const uint32_t a1 =
                packHalfPair(
                    sV[vRow0][d1],
                    sV[vRow0 + 1][d1]
                );

            const uint32_t a2 =
                packHalfPair(
                    sV[vRow1][d0],
                    sV[vRow1 + 1][d0]
                );

            const uint32_t a3 =
                packHalfPair(
                    sV[vRow1][d1],
                    sV[vRow1 + 1][d1]
                );

            // B Fragment：Weight^T
            const uint32_t b0 =
                loadHalfPair(
                    &sWeight[groupId][vRow0]
                );

            const uint32_t b1 =
                loadHalfPair(
                    &sWeight[groupId][vRow1]
                );

            // 直接累加到历史 FP32 Accumulator
            mma16816(
                acc,
                a0,
                a1,
                a2,
                a3,
                b0,
                b1
            );
        }

        // 防止下一轮提前覆盖共享内存
        __syncthreads();
    }

    // ========================================================
    // 第10步：保存每个 Q Head 的局部 m、l
    // ========================================================

    if (laneId == 0)
    {
        #pragma unroll
        for (int i = 0;
             i < HEADS_PER_WARP;
             ++i)
        {
            const int headSlot =
                warpId + i * NUM_WARPS;

            if (headSlot < validHeads)
            {
                const int64_t qHead =
                    qHeadStart + headSlot;

                const int64_t partialId =
                    (batch * H_Q + qHead) * SPLIT_KV +
                    splitId;

                partialM[partialId] = m[i];
                partialL[partialId] = l[i];
            }
        }
    }

    // ========================================================
    // 第11步：保存 Tensor Core PV 局部结果
    // ========================================================

    if (head0 < validHeads)
    {
        const int64_t qHead =
            qHeadStart + head0;

        const int64_t partialId =
            (batch * H_Q + qHead) * SPLIT_KV +
            splitId;

        const int64_t partialOffset =
            partialId * HEAD_DIM;

        partialAcc[partialOffset + row0] =
            acc[0];

        partialAcc[partialOffset + row1] =
            acc[2];
    }

    if (head1 < validHeads)
    {
        const int64_t qHead =
            qHeadStart + head1;

        const int64_t partialId =
            (batch * H_Q + qHead) * SPLIT_KV +
            splitId;

        const int64_t partialOffset =
            partialId * HEAD_DIM;

        partialAcc[partialOffset + row0] =
            acc[1];

        partialAcc[partialOffset + row1] =
            acc[3];
    }
}

// ============================================================
// Kernel 2：并行 Split-KV 结果合并
//
// 相比 V5：
// 1. 并行计算全局最大值
// 2. 并行计算缩放系数
// 3. 并行计算全局指数和
// 4. 将64份局部 Acc 分给4组线程合并
// ============================================================

__global__ void decodeAttentionV6ReduceKernel(
    const float* __restrict__ partialM,
    const float* __restrict__ partialL,
    const float* __restrict__ partialAcc,
    __half* __restrict__ O
)
{
    __shared__ float
        sWarpMax[REDUCE_WARPS];

    __shared__ float
        sWarpSum[REDUCE_WARPS];

    __shared__ float
        sAlpha[SPLIT_KV];

    __shared__ float
        sAcc[REDUCE_GROUPS][HEAD_DIM];

    const int tid =
        threadIdx.x;

    const int warpId =
        tid / WARP_SIZE;

    const int laneId =
        tid % WARP_SIZE;

    const int64_t blockId =
        blockIdx.x;

    const int64_t partialBase =
        blockId * SPLIT_KV;

    const int64_t oOffset =
        blockId * HEAD_DIM;

    // --------------------------------------------------------
    // 第1步：并行寻找全局最大值
    // 前64个线程分别读取64个 Split 的 m
    // --------------------------------------------------------

    float localM = -CUDART_INF_F;
    float localL = 0.0f;

    if (tid < SPLIT_KV)
    {
        const int64_t partialId =
            partialBase + tid;

        localM = partialM[partialId];
        localL = partialL[partialId];

        const float validM =
            (localL > 0.0f)
            ? localM
            : -CUDART_INF_F;

        const float warpMax =
            warpReduceMax(validM);

        if (laneId == 0)
        {
            sWarpMax[warpId] =
                warpMax;
        }
    }

    __syncthreads();

    float m = -CUDART_INF_F;

    #pragma unroll
    for (int w = 0;
         w < REDUCE_WARPS;
         ++w)
    {
        m = fmaxf(m, sWarpMax[w]);
    }

    // --------------------------------------------------------
    // 第2步：并行计算64个 Split 的缩放系数
    // --------------------------------------------------------

    if (tid < SPLIT_KV)
    {
        float alpha = 0.0f;

        // 跳过空 Split
        if (localL > 0.0f)
        {
            alpha =
                expf(localM - m);
        }

        sAlpha[tid] = alpha;

        // 修正各 Split 的局部指数和
        const float scaledL =
            alpha * localL;

        const float warpSum =
            warpReduceSum(scaledL);

        if (laneId == 0)
        {
            sWarpSum[warpId] =
                warpSum;
        }
    }

    __syncthreads();

    // --------------------------------------------------------
    // 第3步：得到全局指数和
    // --------------------------------------------------------

    float l = 0.0f;

    #pragma unroll
    for (int w = 0;
         w < REDUCE_WARPS;
         ++w)
    {
        l += sWarpSum[w];
    }

    // --------------------------------------------------------
    // 第4步：并行合并局部 Acc
    //
    // 256个线程分成4组
    // 每组64个线程
    // 每组负责16个 Split
    // --------------------------------------------------------

    const int reduceGroup =
        tid / HEAD_DIM;

    const int d =
        tid % HEAD_DIM;

    float acc = 0.0f;

    #pragma unroll
    for (int i = reduceGroup;
         i < SPLIT_KV;
         i += REDUCE_GROUPS)
    {
        const float alpha =
            sAlpha[i];

        const int64_t partialId =
            partialBase + i;

        const int64_t partialOffset =
            partialId * HEAD_DIM + d;

        const float localAcc =
            partialAcc[partialOffset];

        acc = fmaf(
            alpha,
            localAcc,
            acc
        );
    }

    // 保存4组线程各自的累加结果
    sAcc[reduceGroup][d] = acc;

    __syncthreads();

    // --------------------------------------------------------
    // 第5步：合并4组结果并完成归一化
    // --------------------------------------------------------

    if (tid < HEAD_DIM)
    {
        float finalAcc = 0.0f;

        #pragma unroll
        for (int g = 0;
             g < REDUCE_GROUPS;
             ++g)
        {
            finalAcc += sAcc[g][tid];
        }

        O[oOffset + tid] =
            __float2half_rn(finalAcc / l);
    }
}

} // namespace v6

namespace tune {

constexpr int HEAD_DIM = 64;
constexpr int BLOCK_SIZE = 128;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

constexpr int KV_TILE = 64;


// Tensor Core MMA Tile
constexpr int MMA_M = 16;
constexpr int MMA_N = 8;
constexpr int MMA_K = 16;

// 一个 Block 最多处理8个 Q Head
constexpr int HEADS_PER_BLOCK = MMA_N;

// 每个 Warp 负责两个 Q Head 的 Softmax
constexpr int HEADS_PER_WARP =
    HEADS_PER_BLOCK / NUM_WARPS;

constexpr int NUM_K_STEPS = HEAD_DIM / MMA_K;

// 128-bit 向量化访存
constexpr int ELEMENTS_PER_VECTOR = 8;

constexpr int VECTORS_PER_ROW =
    HEAD_DIM / ELEMENTS_PER_VECTOR;

// Shared Memory Padding
constexpr int Q_STRIDE = HEAD_DIM + 8;
constexpr int K_STRIDE = HEAD_DIM + 8;
constexpr int V_STRIDE = HEAD_DIM + 8;

constexpr int SCORE_STRIDE = KV_TILE + 8;
constexpr int WEIGHT_STRIDE = KV_TILE + 8;

// 第二阶段使用256个线程并行合并局部结果






static_assert(HEAD_DIM == 64);
static_assert(KV_TILE == NUM_WARPS * MMA_M);
static_assert(HEAD_DIM == NUM_WARPS * MMA_M);
static_assert(HEAD_DIM % MMA_K == 0);
static_assert(KV_TILE % MMA_K == 0);
static_assert(HEADS_PER_BLOCK % NUM_WARPS == 0);




static_assert(Q_STRIDE % ELEMENTS_PER_VECTOR == 0);
static_assert(K_STRIDE % ELEMENTS_PER_VECTOR == 0);
static_assert(V_STRIDE % ELEMENTS_PER_VECTOR == 0);

// ============================================================
// 辅助函数1：将两个FP16元素打包为一个32-bit寄存器
// ============================================================

__device__ __forceinline__ uint32_t packHalfPair(
    __half low,
    __half high
)
{
    const uint32_t lowBits =
        static_cast<uint32_t>(
            __half_as_ushort(low)
        );

    const uint32_t highBits =
        static_cast<uint32_t>(
            __half_as_ushort(high)
        );

    return lowBits | (highBits << 16);
}

// ============================================================
// 辅助函数2：读取两个连续的FP16元素
// ============================================================

__device__ __forceinline__ uint32_t loadHalfPair(
    const __half* ptr
)
{
    return *reinterpret_cast<const uint32_t*>(ptr);
}

// ============================================================
// 辅助函数3：128-bit向量化加载
// 支持非16字节对齐的输入地址
// ============================================================

__device__ __forceinline__ void loadVector8(
    const __half* src,
    __half* dst,
    bool aligned
)
{
    if (aligned)
    {
        const uint4 packed =
            *reinterpret_cast<const uint4*>(src);

        *reinterpret_cast<uint4*>(dst) = packed;
    }
    else
    {
        #pragma unroll
        for (int i = 0; i < ELEMENTS_PER_VECTOR; ++i)
        {
            dst[i] = src[i];
        }
    }
}

// ============================================================
// 辅助函数4：将8个FP16元素清零
// ============================================================

__device__ __forceinline__ void zeroVector8(
    __half* dst
)
{
    *reinterpret_cast<uint4*>(dst) =
        make_uint4(0, 0, 0, 0);
}

// ============================================================
// 辅助函数5：Tensor Core MMA
//
// A：16 × 16，Row Major
// B：16 × 8，Column Major
// C：16 × 8，FP32
//
// FP16输入，FP32累加
// ============================================================

__device__ __forceinline__ void mma16816(
    float* acc,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"

        : "+f"(acc[0]),
          "+f"(acc[1]),
          "+f"(acc[2]),
          "+f"(acc[3])

        : "r"(a0),
          "r"(a1),
          "r"(a2),
          "r"(a3),
          "r"(b0),
          "r"(b1)
    );
}

// ============================================================
// 辅助函数6：Warp 最大值归约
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
// 辅助函数7：Warp 求和归约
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
// Kernel 1：Tensor Core + GQA + Split-KV
// ============================================================

template<int SPLIT_KV, bool TILE_ALIGNED>
__global__ void decodeAttentionTuneKernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    float* __restrict__ partialM,
    float* __restrict__ partialL,
    float* __restrict__ partialAcc,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S,
    int64_t kvCapacity,
    int64_t GROUP_SIZE,
    int64_t groupsPerKV,
    float scale
)
{
    // --------------------------------------------------------
    // Shared Memory
    // --------------------------------------------------------

    // 最多8个 Q Head，不足8个的位置补零
    __shared__ __align__(16)
        __half sQ[HEADS_PER_BLOCK][Q_STRIDE];

    // 所有 Q Head 共同使用 K、V
    __shared__ __align__(16)
        __half sK[KV_TILE][K_STRIDE];

    __shared__ __align__(16)
        __half sV[KV_TILE][V_STRIDE];

    // 每个 Q Head 独立保存 Score
    __shared__ float
        sScore[HEADS_PER_BLOCK][SCORE_STRIDE];

    // FP16 Weight，用于 Tensor Core PV
    __shared__ __align__(16)
        __half sWeight[HEADS_PER_BLOCK][WEIGHT_STRIDE];

    // 每个 Q Head 的历史结果缩放系数
    __shared__ float sAlpha[HEADS_PER_BLOCK];

    // --------------------------------------------------------
    // 第1步：Block 和 Split-KV 映射
    // --------------------------------------------------------

    const int tid = threadIdx.x;

    const int64_t blockId = blockIdx.x;

    const int64_t splitId =
        blockId % SPLIT_KV;

    const int64_t blockGroupId =
        blockId / SPLIT_KV;

    const int64_t headGroup =
        blockGroupId % groupsPerKV;

    const int64_t kvHead =
        (blockGroupId / groupsPerKV) % H_KV;

    const int64_t batch =
        blockGroupId / (H_KV * groupsPerKV);

    // 当前 Block 对应的第一个 Q Head
    const int64_t localQStart =
        headGroup * HEADS_PER_BLOCK;

    const int64_t qHeadStart =
        kvHead * GROUP_SIZE + localQStart;

    // 当前 Block 实际负责的有效 Q Head 数量
    const int64_t remainingHeads =
        GROUP_SIZE - localQStart;

    const int validHeads =
        (remainingHeads < HEADS_PER_BLOCK)
        ? static_cast<int>(remainingHeads)
        : HEADS_PER_BLOCK;

    // --------------------------------------------------------
    // 第2步：计算当前 Block 负责的 KV 行范围
    // --------------------------------------------------------

    // Tune：按照完整 KV Tile 分配 Split-KV 任务
    int64_t kvStart;
    int64_t kvEnd;

    if constexpr (TILE_ALIGNED)
    {
        // V7：按照完整 KV Tile 分段
        const int64_t totalTiles =
            (S + KV_TILE - 1) / KV_TILE;

        const int64_t baseTiles =
            totalTiles / SPLIT_KV;

        const int64_t extraTiles =
            totalTiles % SPLIT_KV;

        const int64_t splitTiles =
            baseTiles + (splitId < extraTiles ? 1 : 0);

        const int64_t startTile =
            splitId * baseTiles +
            (splitId < extraTiles ? splitId : extraTiles);

        kvStart = startTile * KV_TILE;

        const int64_t end =
            (startTile + splitTiles) * KV_TILE;

        kvEnd = end < S ? end : S;
    }
    else
    {
        // V6：按照 KV 行数分段
        const int64_t splitSize =
            (S + SPLIT_KV - 1) / SPLIT_KV;

        kvStart = splitId * splitSize;

        const int64_t end =
            kvStart + splitSize;

        kvEnd = end < S ? end : S;
    }

    // --------------------------------------------------------
    // 第3步：Warp 和 MMA Fragment 映射
    // --------------------------------------------------------

    const int warpId =
        tid / WARP_SIZE;

    const int laneId =
        tid % WARP_SIZE;

    const int groupId =
        laneId / 4;

    const int groupLane =
        laneId % 4;

    // MMA Fragment 中的两个连续列
    const int colPair =
        groupLane * 2;

    // 当前 Warp 对应的16行
    const int warpRowStart =
        warpId * MMA_M;

    const int row0 =
        warpRowStart + groupId;

    const int row1 =
        row0 + 8;

    // MMA 输出矩阵中的两个 Q Head
    const int head0 = colPair;
    const int head1 = colPair + 1;

    // --------------------------------------------------------
    // 第4步：计算全局内存偏移量
    // --------------------------------------------------------

    const int64_t kvOffset =
        (batch * H_KV + kvHead) * kvCapacity * HEAD_DIM;

    // --------------------------------------------------------
    // 第5步：加载所有 Q Head
    // Qwen2.5-0.5B：前7个有效，第8个补零
    // --------------------------------------------------------

    for (int i = tid;
         i < HEADS_PER_BLOCK * HEAD_DIM;
         i += BLOCK_SIZE)
    {
        const int headSlot =
            i / HEAD_DIM;

        const int d =
            i % HEAD_DIM;

        if (headSlot < validHeads)
        {
            const int64_t qHead =
                qHeadStart + headSlot;

            const int64_t qOffset =
                (batch * H_Q + qHead) * HEAD_DIM;

            sQ[headSlot][d] =
                Q[qOffset + d];
        }
        else
        {
            sQ[headSlot][d] =
                __float2half_rn(0.0f);
        }
    }

    __syncthreads();

    // --------------------------------------------------------
    // 第6步：将 Q Fragment 提前加载到寄存器
    // 后续所有 KV Tile 复用这些寄存器
    // --------------------------------------------------------

    uint32_t qFragment[NUM_K_STEPS][2];

    #pragma unroll
    for (int step = 0;
         step < NUM_K_STEPS;
         ++step)
    {
        const int kStart =
            step * MMA_K;

        qFragment[step][0] =
            loadHalfPair(
                &sQ[groupId][kStart + colPair]
            );

        qFragment[step][1] =
            loadHalfPair(
                &sQ[groupId][kStart + colPair + 8]
            );
    }

    // --------------------------------------------------------
    // 第7步：检查 K、V 地址对齐
    // --------------------------------------------------------

    const bool alignedK =
        reinterpret_cast<std::uintptr_t>(K) % 16 == 0;

    const bool alignedV =
        reinterpret_cast<std::uintptr_t>(V) % 16 == 0;

    // --------------------------------------------------------
    // 第8步：初始化 Online Softmax 状态
    //
    // 每个 Warp 负责两个 Q Head 的 Softmax
    // --------------------------------------------------------

    float m[HEADS_PER_WARP];
    float l[HEADS_PER_WARP];

    #pragma unroll
    for (int i = 0;
         i < HEADS_PER_WARP;
         ++i)
    {
        m[i] = -CUDART_INF_F;
        l[i] = 0.0f;
    }

    // Tensor Core PV 的FP32累加寄存器
    float acc[4] = {
        0.0f,
        0.0f,
        0.0f,
        0.0f
    };

    // ========================================================
    // 第9步：遍历当前 Split 内的 KV Tile
    // ========================================================

    for (int64_t tileStart = kvStart;
         tileStart < kvEnd;
         tileStart += KV_TILE)
    {
        const int validCount =
            (kvEnd - tileStart < KV_TILE)
            ? static_cast<int>(kvEnd - tileStart)
            : KV_TILE;

        // ====================================================
        // 第9.1步：协作加载 K、V
        //
        // 所有 Q Head 共同复用这一份 KV Tile
        // ====================================================

        constexpr int VECTOR_COUNT =
            KV_TILE * VECTORS_PER_ROW;

        for (int vec = tid;
             vec < VECTOR_COUNT;
             vec += BLOCK_SIZE)
        {
            const int row =
                vec / VECTORS_PER_ROW;

            const int d =
                (vec % VECTORS_PER_ROW)
                * ELEMENTS_PER_VECTOR;

            if (row < validCount)
            {
                const int64_t globalOffset =
                    kvOffset +
                    (tileStart + row) * HEAD_DIM +
                    d;

                loadVector8(
                    K + globalOffset,
                    &sK[row][d],
                    alignedK
                );

                loadVector8(
                    V + globalOffset,
                    &sV[row][d],
                    alignedV
                );
            }
            else
            {
                // 不足64行的尾部补零
                zeroVector8(&sK[row][d]);
                zeroVector8(&sV[row][d]);
            }
        }

        __syncthreads();

        // ====================================================
        // 第9.2步：Tensor Core QK
        //
        // 计算 K × Q^T
        //
        // K：64 × 64
        // Q^T：64 × 8
        // Score^T：64 × 8
        //
        // 每个 Warp 负责16 × 8
        // ====================================================

        float scoreAcc[4] = {
            0.0f,
            0.0f,
            0.0f,
            0.0f
        };

        #pragma unroll
        for (int step = 0;
             step < NUM_K_STEPS;
             ++step)
        {
            const int kStart =
                step * MMA_K;

            // A Fragment：K
            const uint32_t a0 =
                loadHalfPair(
                    &sK[row0][kStart + colPair]
                );

            const uint32_t a1 =
                loadHalfPair(
                    &sK[row1][kStart + colPair]
                );

            const uint32_t a2 =
                loadHalfPair(
                    &sK[row0][kStart + colPair + 8]
                );

            const uint32_t a3 =
                loadHalfPair(
                    &sK[row1][kStart + colPair + 8]
                );

            // B Fragment：Q^T
            const uint32_t b0 =
                qFragment[step][0];

            const uint32_t b1 =
                qFragment[step][1];

            mma16816(
                scoreAcc,
                a0,
                a1,
                a2,
                a3,
                b0,
                b1
            );
        }

        // ====================================================
        // 第9.3步：将 Score 写入共享内存
        //
        // 恢复为 Head × KV 行的逻辑布局
        // ====================================================

        sScore[head0][row0] =
            (row0 < validCount)
            ? scoreAcc[0] * scale
            : -CUDART_INF_F;

        sScore[head1][row0] =
            (row0 < validCount)
            ? scoreAcc[1] * scale
            : -CUDART_INF_F;

        sScore[head0][row1] =
            (row1 < validCount)
            ? scoreAcc[2] * scale
            : -CUDART_INF_F;

        sScore[head1][row1] =
            (row1 < validCount)
            ? scoreAcc[3] * scale
            : -CUDART_INF_F;

        __syncthreads();

        // ====================================================
        // 第9.4步：Online Softmax
        //
        // 每个 Warp 独立处理两个 Q Head
        // 每个 Q Head 的 m、l 完全独立
        // ====================================================

        #pragma unroll
        for (int i = 0;
             i < HEADS_PER_WARP;
             ++i)
        {
            const int headSlot =
                warpId + i * NUM_WARPS;

            // 每个线程读取两个 Score
            const int scoreRow0 =
                laneId;

            const int scoreRow1 =
                laneId + WARP_SIZE;

            const float score0 =
                sScore[headSlot][scoreRow0];

            const float score1 =
                sScore[headSlot][scoreRow1];

            // 当前线程的局部最大值
            const float localMax =
                fmaxf(score0, score1);

            // 当前 Tile 的最大值
            float tileMax =
                warpReduceMax(localMax);

            tileMax = __shfl_sync(
                0xffffffff,
                tileMax,
                0
            );

            // 更新历史最大值
            const float mNew =
                fmaxf(m[i], tileMax);

            // 历史结果缩放系数
            const float alpha =
                expf(m[i] - mNew);

            // 计算当前 Tile 的指数权重
            float weight0 = 0.0f;
            float weight1 = 0.0f;

            if (scoreRow0 < validCount)
            {
                weight0 =
                    expf(score0 - mNew);
            }

            if (scoreRow1 < validCount)
            {
                weight1 =
                    expf(score1 - mNew);
            }

            // Weight 转换为FP16，用于 Tensor Core PV
            sWeight[headSlot][scoreRow0] =
                __float2half_rn(weight0);

            sWeight[headSlot][scoreRow1] =
                __float2half_rn(weight1);

            // 指数和保持FP32
            const float localSum =
                weight0 + weight1;

            float tileSum =
                warpReduceSum(localSum);

            tileSum = __shfl_sync(
                0xffffffff,
                tileSum,
                0
            );

            // 更新历史指数和
            l[i] =
                fmaf(alpha, l[i], tileSum);

            m[i] = mNew;

            // 保存历史累加结果缩放系数
            if (laneId == 0)
            {
                sAlpha[headSlot] = alpha;
            }
        }

        __syncthreads();

        // ====================================================
        // 第9.5步：缩放历史 PV 累加结果
        // ====================================================

        const float alpha0 =
            sAlpha[head0];

        const float alpha1 =
            sAlpha[head1];

        acc[0] *= alpha0;
        acc[1] *= alpha1;
        acc[2] *= alpha0;
        acc[3] *= alpha1;

        // ====================================================
        // 第9.6步：Tensor Core PV
        //
        // 计算 V^T × Weight^T
        //
        // V^T：64 × 64
        // Weight^T：64 × 8
        // Acc^T：64 × 8
        //
        // 每个 Warp 负责16 × 8
        // ====================================================

        const int d0 = row0;
        const int d1 = row1;

        #pragma unroll
        for (int step = 0;
             step < KV_TILE / MMA_K;
             ++step)
        {
            const int kStart =
                step * MMA_K;

            const int vRow0 =
                kStart + colPair;

            const int vRow1 =
                vRow0 + 8;

            // A Fragment：V^T
            const uint32_t a0 =
                packHalfPair(
                    sV[vRow0][d0],
                    sV[vRow0 + 1][d0]
                );

            const uint32_t a1 =
                packHalfPair(
                    sV[vRow0][d1],
                    sV[vRow0 + 1][d1]
                );

            const uint32_t a2 =
                packHalfPair(
                    sV[vRow1][d0],
                    sV[vRow1 + 1][d0]
                );

            const uint32_t a3 =
                packHalfPair(
                    sV[vRow1][d1],
                    sV[vRow1 + 1][d1]
                );

            // B Fragment：Weight^T
            const uint32_t b0 =
                loadHalfPair(
                    &sWeight[groupId][vRow0]
                );

            const uint32_t b1 =
                loadHalfPair(
                    &sWeight[groupId][vRow1]
                );

            // 直接累加到历史 FP32 Accumulator
            mma16816(
                acc,
                a0,
                a1,
                a2,
                a3,
                b0,
                b1
            );
        }

        // 防止下一轮提前覆盖共享内存
        __syncthreads();
    }

    // ========================================================
    // 第10步：保存每个 Q Head 的局部 m、l
    // ========================================================

    if (laneId == 0)
    {
        #pragma unroll
        for (int i = 0;
             i < HEADS_PER_WARP;
             ++i)
        {
            const int headSlot =
                warpId + i * NUM_WARPS;

            if (headSlot < validHeads)
            {
                const int64_t qHead =
                    qHeadStart + headSlot;

                const int64_t partialId =
                    (batch * H_Q + qHead) * SPLIT_KV +
                    splitId;

                partialM[partialId] = m[i];
                partialL[partialId] = l[i];
            }
        }
    }

    // ========================================================
    // 第11步：保存 Tensor Core PV 局部结果
    // ========================================================

    if (head0 < validHeads)
    {
        const int64_t qHead =
            qHeadStart + head0;

        const int64_t partialId =
            (batch * H_Q + qHead) * SPLIT_KV +
            splitId;

        const int64_t partialOffset =
            partialId * HEAD_DIM;

        partialAcc[partialOffset + row0] =
            acc[0];

        partialAcc[partialOffset + row1] =
            acc[2];
    }

    if (head1 < validHeads)
    {
        const int64_t qHead =
            qHeadStart + head1;

        const int64_t partialId =
            (batch * H_Q + qHead) * SPLIT_KV +
            splitId;

        const int64_t partialOffset =
            partialId * HEAD_DIM;

        partialAcc[partialOffset + row0] =
            acc[1];

        partialAcc[partialOffset + row1] =
            acc[3];
    }
}

// ============================================================
// Kernel 2：并行 Split-KV 结果合并
//
// 相比 V5：
// 1. 并行计算全局最大值
// 2. 并行计算缩放系数
// 3. 并行计算全局指数和
// 4. 将64份局部 Acc 分给4组线程合并
// ============================================================

template<int SPLIT_KV, int REDUCE_BLOCK_SIZE>
__global__ void decodeAttentionTuneReduceKernel(
    const float* __restrict__ partialM,
    const float* __restrict__ partialL,
    const float* __restrict__ partialAcc,
    __half* __restrict__ O
)
{
    constexpr int REDUCE_GROUPS =
        REDUCE_BLOCK_SIZE / HEAD_DIM;

    constexpr int REQUIRED_THREADS =
        ((SPLIT_KV + WARP_SIZE - 1) / WARP_SIZE)
        * WARP_SIZE;

    constexpr int ACTIVE_THREADS =
        REQUIRED_THREADS < REDUCE_BLOCK_SIZE
        ? REQUIRED_THREADS
        : REDUCE_BLOCK_SIZE;

    constexpr int ACTIVE_WARPS =
        ACTIVE_THREADS / WARP_SIZE;

    static_assert(SPLIT_KV > 0);
    static_assert(REDUCE_BLOCK_SIZE % HEAD_DIM == 0);

    __shared__ float sWarpMax[ACTIVE_WARPS];
    __shared__ float sWarpSum[ACTIVE_WARPS];
    __shared__ float sAlpha[SPLIT_KV];
    __shared__ float sAcc[REDUCE_GROUPS][HEAD_DIM];

    const int tid = threadIdx.x;
    const int warpId = tid / WARP_SIZE;
    const int laneId = tid % WARP_SIZE;

    const int64_t blockId = blockIdx.x;

    const int64_t partialBase =
        blockId * SPLIT_KV;

    const int64_t oOffset =
        blockId * HEAD_DIM;

    // --------------------------------------------------------
    // 第1步：并行计算所有 Split 的最大值
    // --------------------------------------------------------

    if (tid < ACTIVE_THREADS)
    {
        float localMax = -CUDART_INF_F;

        #pragma unroll
        for (int i = tid;
             i < SPLIT_KV;
             i += ACTIVE_THREADS)
        {
            const int64_t partialId =
                partialBase + i;

            const float localL =
                partialL[partialId];

            if (localL > 0.0f)
            {
                localMax = fmaxf(
                    localMax,
                    partialM[partialId]
                );
            }
        }

        const float warpMax =
            warpReduceMax(localMax);

        if (laneId == 0)
        {
            sWarpMax[warpId] = warpMax;
        }
    }

    __syncthreads();

    float m = -CUDART_INF_F;

    #pragma unroll
    for (int w = 0; w < ACTIVE_WARPS; ++w)
    {
        m = fmaxf(m, sWarpMax[w]);
    }

    // --------------------------------------------------------
    // 第2步：计算缩放系数与指数和
    // --------------------------------------------------------

    if (tid < ACTIVE_THREADS)
    {
        float localSum = 0.0f;

        #pragma unroll
        for (int i = tid;
             i < SPLIT_KV;
             i += ACTIVE_THREADS)
        {
            const int64_t partialId =
                partialBase + i;

            const float localL =
                partialL[partialId];

            float alpha = 0.0f;

            if (localL > 0.0f)
            {
                const float localM =
                    partialM[partialId];

                alpha = expf(localM - m);
            }

            sAlpha[i] = alpha;

            localSum = fmaf(
                alpha,
                localL,
                localSum
            );
        }

        const float warpSum =
            warpReduceSum(localSum);

        if (laneId == 0)
        {
            sWarpSum[warpId] = warpSum;
        }
    }

    __syncthreads();

    float l = 0.0f;

    #pragma unroll
    for (int w = 0; w < ACTIVE_WARPS; ++w)
    {
        l += sWarpSum[w];
    }

    // --------------------------------------------------------
    // 第3步：分组并行合并局部 Acc
    // --------------------------------------------------------

    const int reduceGroup =
        tid / HEAD_DIM;

    const int d =
        tid % HEAD_DIM;

    float acc = 0.0f;

    #pragma unroll
    for (int i = reduceGroup;
         i < SPLIT_KV;
         i += REDUCE_GROUPS)
    {
        const float alpha =
            sAlpha[i];

        const int64_t partialId =
            partialBase + i;

        const int64_t partialOffset =
            partialId * HEAD_DIM + d;

        const float localAcc =
            partialAcc[partialOffset];

        acc = fmaf(
            alpha,
            localAcc,
            acc
        );
    }

    sAcc[reduceGroup][d] = acc;

    __syncthreads();

    // --------------------------------------------------------
    // 第4步：最终归一化
    // --------------------------------------------------------

    if (tid < HEAD_DIM)
    {
        float finalAcc = 0.0f;

        #pragma unroll
        for (int g = 0; g < REDUCE_GROUPS; ++g)
        {
            finalAcc += sAcc[g][tid];
        }

        O[oOffset + tid] =
            __float2half_rn(finalAcc / l);
    }
}

} // namespace tune


constexpr int TARGET_H_Q = 14;
constexpr int TARGET_H_KV = 2;
constexpr int TARGET_HEAD_DIM = 64;

constexpr int REDUCE_BLOCK_SIZE = 256;
constexpr int KV_TILE = 64;

// ============================================================
// Tune 参数配置
// ============================================================

struct TuneConfig
{
    int splitKV;
    bool tileAligned;
};

// ============================================================
// 根据 Batch 和序列长度选择 Tune 参数
// ============================================================

TuneConfig selectTuneConfig(
    int64_t B,
    int64_t S
)
{
    TuneConfig config;

    config.tileAligned = false;

    // --------------------------------------------------------
    // Batch = 1
    // --------------------------------------------------------

    if (B == 1)
    {
        if (S <= 1024)
        {
            config.splitKV = 32;
        }
        else if (S <= 4096)
        {
            config.splitKV = 64;
        }
        else
        {
            config.splitKV = 128;
        }
    }

    // --------------------------------------------------------
    // Batch = 2
    // --------------------------------------------------------

    else if (B == 2)
    {
        if (S <= 512)
        {
            config.splitKV = 16;
        }
        else if (S <= 2048)
        {
            config.splitKV = 32;
        }
        else
        {
            config.splitKV = 64;
        }
    }

    // --------------------------------------------------------
    // Batch = 4
    // --------------------------------------------------------

    else
    {
        if (S <= 1024)
        {
            config.splitKV = 16;
        }
        else
        {
            config.splitKV = 32;
        }
    }

    // --------------------------------------------------------
    // 4096之后的第一个尾部Tile
    // 根据参数搜索结果，优先使用Tile对齐分段
    // --------------------------------------------------------

    if (S > 4096 && S <= 4096 + KV_TILE)
    {
        config.tileAligned = true;
    }

    return config;
}

// Decode Attention 执行路径
enum class DecodePath
{
    V2,
    V3,
    V6,
    Tune
};

// Decode Attention 执行计划
struct DecodePlan
{
    DecodePath path;
    int splitKV;
    bool tileAligned;
    std::size_t workspaceBytes;
};

// 保留原有 Final 版本的分派规则
DecodePlan selectDecodePlan(
    int64_t B,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S
)
{
    if (
        H_Q != TARGET_H_Q ||
        H_KV != TARGET_H_KV ||
        (B != 1 && B != 2 && B != 4)
    )
    {
        return {
            DecodePath::V3,
            v3::SPLIT_KV,
            false,
            0
        };
    }

    if (B == 1)
    {
        if (S <= 32)
        {
            return {
                DecodePath::V2, 0, false, 0
            };
        }

        if (S <= 256)
        {
            return {
                DecodePath::V3,
                v3::SPLIT_KV,
                false,
                0
            };
        }

        if (S >= 2048 && S <= 4096)
        {
            return {
                DecodePath::V6,
                v6::SPLIT_KV,
                false,
                0
            };
        }
    }
    else if (B == 2)
    {
        if (S <= 48)
        {
            return {
                DecodePath::V2, 0, false, 0
            };
        }

        if (S <= 256)
        {
            return {
                DecodePath::V3,
                v3::SPLIT_KV,
                false,
                0
            };
        }

        if (S >= 3072 && S <= 4096)
        {
            return {
                DecodePath::V6,
                v6::SPLIT_KV,
                false,
                0
            };
        }
    }
    else if (B == 4)
    {
        if (S <= 48)
        {
            return {
                DecodePath::V2,
                0,
                false,
                0
            };
        }
    }

    const TuneConfig config =
        selectTuneConfig(B, S);

    return {
        DecodePath::Tune,
        config.splitKV,
        config.tileAligned,
        0
    };
}

// 检查维度并计算 Workspace 大小
DecodePlan makeDecodePlan(
    int64_t B,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S
)
{
    detail::require(
        B > 0 &&
        H_Q > 0 &&
        H_KV > 0 &&
        S > 0,
        "Decode dimensions must be positive"
    );

    detail::require(
        H_Q % H_KV == 0,
        "Invalid Decode GQA ratio"
    );

    constexpr int64_t MAX_INT =
        std::numeric_limits<int>::max();

    detail::require(
        B <= MAX_INT &&
        H_Q <= MAX_INT &&
        H_KV <= MAX_INT &&
        S <= MAX_INT,
        "Decode dimension exceeds kernel limits"
    );

    DecodePlan plan =
        selectDecodePlan(
            B, H_Q, H_KV, S
        );

    const int splits =
        plan.splitKV > 0
        ? plan.splitKV : 1;

    detail::require(
        B <= MAX_INT / H_Q / splits,
        "Decode grid size exceeds limits"
    );

    // V2 不需要额外显存
    if (plan.splitKV == 0)
        return plan;

    // Split-KV 的 FP32 中间结果数量
    const std::size_t count =
        static_cast<std::size_t>(B) *
        static_cast<std::size_t>(H_Q) *
        plan.splitKV;

    constexpr std::size_t bytesPerPartial =
        (TARGET_HEAD_DIM + 2) * sizeof(float);

    detail::require(
        count <=
        std::numeric_limits<std::size_t>::max()
        / bytesPerPartial,
        "Decode workspace size overflow"
    );

    plan.workspaceBytes =
        count * bytesPerPartial;

    return plan;
}

// 统一管理启动 Kernel 所需参数
struct DecodeArgs
{
    const __half* q;
    const __half* k;
    const __half* v;

    __half* o;

    int64_t B;
    int64_t H_Q;
    int64_t H_KV;
    int64_t S;
    int64_t kvCapacity;
    int64_t groupSize;

    float scale;

    cudaStream_t stream;
};

// Split-KV 中间结果指针
struct PartialBuffers
{
    float* m;
    float* l;
    float* acc;
};

// 从一个 Buffer 划分三个连续区域
PartialBuffers getPartialBuffers(
    Buffer& workspace,
    int64_t B,
    int64_t H_Q,
    int splitKV
)
{
    const std::size_t count =
        static_cast<std::size_t>(B) *
        static_cast<std::size_t>(H_Q) *
        splitKV;

    float* base =
        static_cast<float*>(workspace.data());

    return {
        base,
        base + count,
        base + 2 * count
    };
}

// V2：单 Kernel 路径
void launchV2(
    const DecodeArgs& a
)
{
    const int gridSize =
        static_cast<int>(a.B * a.H_Q);

    v2::decodeAttentionV2Kernel<<<
        gridSize,
        v2::BLOCK_SIZE,
        0,
        a.stream
    >>>(
        a.q,
        a.k,
        a.v,
        a.o,
        a.H_Q,
        a.H_KV,
        a.S,
        a.kvCapacity,
        a.groupSize,
        a.scale
    );

    CUDA_CHECK(cudaGetLastError());
}

// V3：CUDA Core Split-KV
void launchV3(
    const DecodeArgs& a,
    const PartialBuffers& p
)
{
    const int gridSize =
        static_cast<int>(
            a.B * a.H_Q * v3::SPLIT_KV
        );

    const int reduceGridSize =
        static_cast<int>(a.B * a.H_Q);

    v3::decodeAttentionV3Kernel<<<
        gridSize,
        v3::BLOCK_SIZE,
        0,
        a.stream
    >>>(
        a.q,
        a.k,
        a.v,
        p.m,
        p.l,
        p.acc,
        a.H_Q,
        a.H_KV,
        a.S,
        a.kvCapacity,
        a.groupSize,
        a.scale
    );

    CUDA_CHECK(cudaGetLastError());

    v3::decodeAttentionV3ReduceKernel<<<
        reduceGridSize,
        v3::REDUCE_BLOCK_SIZE,
        0,
        a.stream
    >>>(
        p.m,
        p.l,
        p.acc,
        a.o
    );

    CUDA_CHECK(cudaGetLastError());
}

// V6：Tensor Core Split-KV
void launchV6(
    const DecodeArgs& a,
    const PartialBuffers& p
)
{
    const int64_t groupsPerKV =
        (
            a.groupSize +
            v6::HEADS_PER_BLOCK - 1
        ) / v6::HEADS_PER_BLOCK;

    const int gridSize =
        static_cast<int>(
            a.B * a.H_KV *
            groupsPerKV * v6::SPLIT_KV
        );

    const int reduceGridSize =
        static_cast<int>(a.B * a.H_Q);

    v6::decodeAttentionV6Kernel<<<
        gridSize,
        v6::BLOCK_SIZE,
        0,
        a.stream
    >>>(
        a.q,
        a.k,
        a.v,
        p.m,
        p.l,
        p.acc,
        a.H_Q,
        a.H_KV,
        a.S,
        a.kvCapacity,
        a.groupSize,
        groupsPerKV,
        a.scale
    );

    CUDA_CHECK(cudaGetLastError());

    v6::decodeAttentionV6ReduceKernel<<<
        reduceGridSize,
        v6::REDUCE_BLOCK_SIZE,
        0,
        a.stream
    >>>(
        p.m,
        p.l,
        p.acc,
        a.o
    );

    CUDA_CHECK(cudaGetLastError());
}

// Tune：模板化 Tensor Core Split-KV
template<int SPLITS, bool TILE_ALIGNED>
void launchTuneImpl(
    const DecodeArgs& a,
    const PartialBuffers& p
)
{
    const int64_t groupsPerKV =
        (
            a.groupSize +
            tune::HEADS_PER_BLOCK - 1
        ) / tune::HEADS_PER_BLOCK;

    const int gridSize =
        static_cast<int>(
            a.B * a.H_KV *
            groupsPerKV * SPLITS
        );

    const int reduceGridSize =
        static_cast<int>(a.B * a.H_Q);

    tune::decodeAttentionTuneKernel<
        SPLITS,
        TILE_ALIGNED
    ><<<
        gridSize,
        tune::BLOCK_SIZE,
        0,
        a.stream
    >>>(
        a.q,
        a.k,
        a.v,
        p.m,
        p.l,
        p.acc,
        a.H_Q,
        a.H_KV,
        a.S,
        a.kvCapacity,
        a.groupSize,
        groupsPerKV,
        a.scale
    );

    CUDA_CHECK(cudaGetLastError());

    tune::decodeAttentionTuneReduceKernel<
        SPLITS,
        REDUCE_BLOCK_SIZE
    ><<<
        reduceGridSize,
        REDUCE_BLOCK_SIZE,
        0,
        a.stream
    >>>(
        p.m,
        p.l,
        p.acc,
        a.o
    );

    CUDA_CHECK(cudaGetLastError());
}

// 根据 Tile 对齐策略选择模板
template<int SPLITS>
void launchTuneAligned(
    const DecodeArgs& a,
    const PartialBuffers& p,
    bool tileAligned
)
{
    if (tileAligned)
    {
        launchTuneImpl<SPLITS, true>(a, p);
    }
    else
    {
        launchTuneImpl<SPLITS, false>(a, p);
    }
}

// 最终使用的四种 Split-KV 数量
void launchTune(
    const DecodeArgs& a,
    const PartialBuffers& p,
    const DecodePlan& plan
)
{
    switch (plan.splitKV)
    {
        case 16:
            launchTuneAligned<16>(
                a, p, plan.tileAligned
            );
            break;

        case 32:
            launchTuneAligned<32>(
                a, p, plan.tileAligned
            );
            break;

        case 64:
            launchTuneAligned<64>(
                a, p, plan.tileAligned
            );
            break;

        case 128:
            launchTuneAligned<128>(
                a, p, plan.tileAligned
            );
            break;

        default:
            detail::require(
                false,
                "Invalid Decode split count"
            );
    }
}

} // namespace

// 查询原生 Decode Attention 工作空间大小
std::size_t decodeAttentionWorkspaceBytes(
    int64_t B,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S
)
{
    return makeDecodePlan(
        B, H_Q, H_KV, S
    ).workspaceBytes;
}

// 原生 Decode Attention 接口
void decodeAttentionCached(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    Tensor& O,
    int64_t validSeqLen,
    Buffer& workspace,
    const CudaContext& context
)
{
    detail::checkTensor(Q, context);
    detail::checkTensor(K, context);
    detail::checkTensor(V, context);
    detail::checkTensor(O, context);

    // 检查数据类型
    detail::require(
        Q.dtype() == DType::FP16 &&
        K.dtype() == DType::FP16 &&
        V.dtype() == DType::FP16 &&
        O.dtype() == DType::FP16,
        "Decode Attention requires FP16 tensors"
    );

    // 检查 BHSD 布局
    detail::require(
        Q.ndim() == 4 &&
        K.ndim() == 4 &&
        V.ndim() == 4 &&
        O.ndim() == 4,
        "Expected BHSD tensors"
    );

    detail::require(
        K.shape() == V.shape(),
        "K and V must have identical shapes"
    );

    detail::require(
        O.shape() == Q.shape(),
        "Output shape must match Q"
    );

    detail::require(
        Q.shape()[0] == K.shape()[0],
        "Batch sizes must match"
    );

    detail::require(
        Q.shape()[2] == 1,
        "Decode Q must have sequence length 1"
    );

    detail::require(
        Q.shape()[3] == TARGET_HEAD_DIM &&
        K.shape()[3] == TARGET_HEAD_DIM,
        "Head dimension must be 64"
    );

    detail::require(
        &O != &Q &&
        &O != &K &&
        &O != &V,
        "Decode output alias is unsupported"
    );

    const int64_t B = Q.shape()[0];
    const int64_t H_Q = Q.shape()[1];
    const int64_t H_KV = K.shape()[1];
    const int64_t kvCapacity = K.shape()[2];

    const int64_t S = validSeqLen;

    detail::require(
        S > 0 && S <= kvCapacity,
        "Invalid Decode KV valid length"
    );

    const DecodePlan plan =
        makeDecodePlan(
            B, H_Q, H_KV, S
        );

    // 检查临时显存容量和设备
    if (plan.workspaceBytes > 0)
    {
        detail::require(
            workspace.device() == context.device(),
            "Decode workspace device mismatch"
        );

        detail::require(
            workspace.data() != nullptr &&
            workspace.bytes() >= plan.workspaceBytes,
            "Insufficient Decode workspace"
        );
    }

    ScopedCudaDevice guard(
        context.device().index()
    );

    const DecodeArgs args{
        detail::dataPtr<__half>(Q),
        detail::dataPtr<__half>(K),
        detail::dataPtr<__half>(V),
        detail::dataPtr<__half>(O),

        B,
        H_Q,
        H_KV,
        S,
        kvCapacity,
        H_Q / H_KV,

        1.0f / std::sqrt(
            static_cast<float>(TARGET_HEAD_DIM)
        ),

        context.stream()
    };

    // V2 不使用 Workspace
    if (plan.path == DecodePath::V2)
    {
        launchV2(args);
        return;
    }

    // 从 Workspace 划分三个中间结果区域
    const PartialBuffers partial =
        getPartialBuffers(
            workspace,
            B,
            H_Q,
            plan.splitKV
        );

    switch (plan.path)
    {
        case DecodePath::V3:
            launchV3(args, partial);
            break;

        case DecodePath::V6:
            launchV6(args, partial);
            break;

        case DecodePath::Tune:
            launchTune(args, partial, plan);
            break;

        default:
            detail::require(
                false,
                "Invalid Decode Attention path"
            );
    }
}


// 兼容原有的紧凑 BHSD 布局
void decodeAttention(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    Tensor& O,
    Buffer& workspace,
    const CudaContext& context
)
{
    detail::require(
        K.ndim() == 4,
        "Expected BHSD tensors"
    );

    decodeAttentionCached(
        Q, K, V, O,
        K.shape()[2],
        workspace,
        context
    );
}

} // namespace minillm::ops
