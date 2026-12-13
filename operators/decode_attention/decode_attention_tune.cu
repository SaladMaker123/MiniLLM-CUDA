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
        (batch * H_KV + kvHead) * S * HEAD_DIM;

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

} // namespace

// ============================================================
// Host 接口
// ============================================================

template<
    int SPLIT_KV,
    int REDUCE_BLOCK_SIZE,
    bool TILE_ALIGNED
>
at::Tensor decodeAttentionTuneImpl(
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
    // 第2步：获取 Tensor 维度
    // --------------------------------------------------------

    const int64_t B = Q.size(0);
    const int64_t H_Q = Q.size(1);
    const int64_t H_KV = K.size(1);
    const int64_t S = K.size(2);
    const int64_t D = Q.size(3);

    // --------------------------------------------------------
    // 第3步：检查 Tensor 维度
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

    const int64_t GROUP_SIZE =
        H_Q / H_KV;

    // 支持超过8个 Q Head 的 GQA Group
    const int64_t groupsPerKV =
        (GROUP_SIZE + HEADS_PER_BLOCK - 1)
        / HEADS_PER_BLOCK;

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

    at::Tensor O =
        at::empty_like(Q);

    const auto partialOptions =
        Q.options().dtype(at::kFloat);

    at::Tensor partialM = at::empty(
        {B, H_Q, SPLIT_KV},
        partialOptions
    );

    at::Tensor partialL = at::empty(
        {B, H_Q, SPLIT_KV},
        partialOptions
    );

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
    // 第9步：计算 Grid Size
    // --------------------------------------------------------

    const int64_t gridSize =
        B * H_KV * groupsPerKV * SPLIT_KV;

    const int64_t reduceGridSize =
        B * H_Q;

    // --------------------------------------------------------
    // 第10步：启动 Tensor Core Attention Kernel
    // --------------------------------------------------------

    decodeAttentionTuneKernel<SPLIT_KV, TILE_ALIGNED><<<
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
        groupsPerKV,
        scale
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // --------------------------------------------------------
    // 第11步：启动并行 Split-KV Reduce Kernel
    // --------------------------------------------------------

    decodeAttentionTuneReduceKernel<SPLIT_KV, REDUCE_BLOCK_SIZE><<<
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

// ============================================================
// Final Tune 参数分发接口
// ============================================================

at::Tensor decodeAttentionTune(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    int64_t splitKV,
    int64_t reduceBlockSize,
    bool tileAligned
)
{

    if (splitKV == 16 && reduceBlockSize == 64)
    {
        if (tileAligned)
        {
            return decodeAttentionTuneImpl<
                16, 64, true
            >(Q, K, V);
        }

        return decodeAttentionTuneImpl<
            16, 64, false
        >(Q, K, V);
    }

    if (splitKV == 16 && reduceBlockSize == 128)
    {
        if (tileAligned)
        {
            return decodeAttentionTuneImpl<
                16, 128, true
            >(Q, K, V);
        }

        return decodeAttentionTuneImpl<
            16, 128, false
        >(Q, K, V);
    }

    if (splitKV == 16 && reduceBlockSize == 256)
    {
        if (tileAligned)
        {
            return decodeAttentionTuneImpl<
                16, 256, true
            >(Q, K, V);
        }

        return decodeAttentionTuneImpl<
            16, 256, false
        >(Q, K, V);
    }

    if (splitKV == 32 && reduceBlockSize == 64)
    {
        if (tileAligned)
        {
            return decodeAttentionTuneImpl<
                32, 64, true
            >(Q, K, V);
        }

        return decodeAttentionTuneImpl<
            32, 64, false
        >(Q, K, V);
    }

    if (splitKV == 32 && reduceBlockSize == 128)
    {
        if (tileAligned)
        {
            return decodeAttentionTuneImpl<
                32, 128, true
            >(Q, K, V);
        }

        return decodeAttentionTuneImpl<
            32, 128, false
        >(Q, K, V);
    }

    if (splitKV == 32 && reduceBlockSize == 256)
    {
        if (tileAligned)
        {
            return decodeAttentionTuneImpl<
                32, 256, true
            >(Q, K, V);
        }

        return decodeAttentionTuneImpl<
            32, 256, false
        >(Q, K, V);
    }

    if (splitKV == 64 && reduceBlockSize == 64)
    {
        if (tileAligned)
        {
            return decodeAttentionTuneImpl<
                64, 64, true
            >(Q, K, V);
        }

        return decodeAttentionTuneImpl<
            64, 64, false
        >(Q, K, V);
    }

    if (splitKV == 64 && reduceBlockSize == 128)
    {
        if (tileAligned)
        {
            return decodeAttentionTuneImpl<
                64, 128, true
            >(Q, K, V);
        }

        return decodeAttentionTuneImpl<
            64, 128, false
        >(Q, K, V);
    }

    if (splitKV == 64 && reduceBlockSize == 256)
    {
        if (tileAligned)
        {
            return decodeAttentionTuneImpl<
                64, 256, true
            >(Q, K, V);
        }

        return decodeAttentionTuneImpl<
            64, 256, false
        >(Q, K, V);
    }

    if (splitKV == 128 && reduceBlockSize == 64)
    {
        if (tileAligned)
        {
            return decodeAttentionTuneImpl<
                128, 64, true
            >(Q, K, V);
        }

        return decodeAttentionTuneImpl<
            128, 64, false
        >(Q, K, V);
    }

    if (splitKV == 128 && reduceBlockSize == 128)
    {
        if (tileAligned)
        {
            return decodeAttentionTuneImpl<
                128, 128, true
            >(Q, K, V);
        }

        return decodeAttentionTuneImpl<
            128, 128, false
        >(Q, K, V);
    }

    if (splitKV == 128 && reduceBlockSize == 256)
    {
        if (tileAligned)
        {
            return decodeAttentionTuneImpl<
                128, 256, true
            >(Q, K, V);
        }

        return decodeAttentionTuneImpl<
            128, 256, false
        >(Q, K, V);
    }

    TORCH_CHECK(
        false,
        "Unsupported Decode Attention Tune configuration"
    );

    return at::Tensor();
}
