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

constexpr int SPLIT_KV = 32;
constexpr int REDUCE_BLOCK_SIZE = HEAD_DIM;

// V5：一个 Block 最多负责两个 Q Head
constexpr int HEADS_PER_BLOCK = 2;
constexpr int THREADS_PER_HEAD = BLOCK_SIZE / HEADS_PER_BLOCK;
constexpr int WARPS_PER_HEAD = THREADS_PER_HEAD / WARP_SIZE;

constexpr int GROUP_SIZE_QK = 8;
constexpr int ELEMENTS_PER_THREAD = 8;

constexpr int NUM_GROUPS = THREADS_PER_HEAD / GROUP_SIZE_QK;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

constexpr int VECTORS_PER_ROW = HEAD_DIM / ELEMENTS_PER_THREAD;

static_assert(HEAD_DIM == GROUP_SIZE_QK * ELEMENTS_PER_THREAD);
static_assert(BLOCK_SIZE % HEADS_PER_BLOCK == 0);
static_assert(THREADS_PER_HEAD % WARP_SIZE == 0);
static_assert(WARP_SIZE % GROUP_SIZE_QK == 0);
static_assert(KV_TILE % NUM_GROUPS == 0);
static_assert(THREADS_PER_HEAD == HEAD_DIM);
static_assert(THREADS_PER_HEAD == KV_TILE);

// ============================================================
// 辅助函数1：拆分FP16数据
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
// 辅助函数2：128-bit向量化加载到共享内存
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
        for (int i = 0; i < ELEMENTS_PER_THREAD; ++i)
        {
            dst[i] = src[i];
        }
    }
}

// ============================================================
// 辅助函数3：8线程 Group 内求和归约
// ============================================================

__device__ __forceinline__ float groupReduceSum(float value)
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
// 辅助函数4：Warp 内最大值归约
// ============================================================

__device__ __forceinline__ float warpReduceMax(float value)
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
// 辅助函数5：Warp 内求和归约
// ============================================================

__device__ __forceinline__ float warpReduceSum(float value)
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
// 辅助函数6：单个 Q Head 的最大值归约
// ============================================================

__device__ __forceinline__ float headReduceMax(
    float value,
    float* sWarpReduce
)
{
    const int tid = threadIdx.x;

    const int warpId = tid / WARP_SIZE;
    const int laneId = tid % WARP_SIZE;

    const int headSlot = tid / THREADS_PER_HEAD;

    value = warpReduceMax(value);

    if (laneId == 0)
    {
        sWarpReduce[warpId] = value;
    }

    __syncthreads();

    const int warpStart =
        headSlot * WARPS_PER_HEAD;

    float result = -CUDART_INF_F;

    #pragma unroll
    for (int w = 0; w < WARPS_PER_HEAD; ++w)
    {
        result = fmaxf(
            result,
            sWarpReduce[warpStart + w]
        );
    }

    __syncthreads();

    return result;
}

// ============================================================
// 辅助函数7：单个 Q Head 的求和归约
// ============================================================

__device__ __forceinline__ float headReduceSum(
    float value,
    float* sWarpReduce
)
{
    const int tid = threadIdx.x;

    const int warpId = tid / WARP_SIZE;
    const int laneId = tid % WARP_SIZE;

    const int headSlot = tid / THREADS_PER_HEAD;

    value = warpReduceSum(value);

    if (laneId == 0)
    {
        sWarpReduce[warpId] = value;
    }

    __syncthreads();

    const int warpStart =
        headSlot * WARPS_PER_HEAD;

    float result = 0.0f;

    #pragma unroll
    for (int w = 0; w < WARPS_PER_HEAD; ++w)
    {
        result += sWarpReduce[warpStart + w];
    }

    __syncthreads();

    return result;
}

// ============================================================
// Kernel 1：Split-KV + GQA 数据复用
// ============================================================

__global__ void decodeAttentionV5Kernel(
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
    // 两个 Q Head 分别保存自己的 Q、Score、Weight
    __shared__ float sQ[HEADS_PER_BLOCK][HEAD_DIM];

    __shared__ float sReduce[HEADS_PER_BLOCK][KV_TILE];

    __shared__ float sWeight[HEADS_PER_BLOCK][KV_TILE];

    __shared__ float sWarpReduce[NUM_WARPS];

    // 两个 Q Head 共享同一份 K、V Tile
    __shared__ __align__(16) __half sK[KV_TILE * HEAD_DIM];

    __shared__ __align__(16) __half sV[KV_TILE * HEAD_DIM];

    // --------------------------------------------------------
    // 第1步：Block、Batch、KV Head 与 Split 映射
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

    // --------------------------------------------------------
    // 第2步：Block 内部的 Q Head 与线程映射
    // --------------------------------------------------------

    // 当前线程负责 Block 内部的哪个 Q Head
    const int headSlot =
        tid / THREADS_PER_HEAD;

    // 当前线程在该 Q Head 内部的局部编号
    const int headTid =
        tid % THREADS_PER_HEAD;

    // 当前 Q Head 在 GQA Group 内部的编号
    const int64_t localQHead =
        headGroup * HEADS_PER_BLOCK + headSlot;

    // 处理 GQA Group Size 为奇数的情况
    const bool validHead =
        localQHead < GROUP_SIZE;

    // 当前 Batch 内部的 Q Head 编号
    const int64_t qHead =
        kvHead * GROUP_SIZE + localQHead;

    // --------------------------------------------------------
    // 第3步：计算当前 Block 负责的 KV 行范围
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
    // 第4步：QK 线程组映射
    // --------------------------------------------------------

    const int groupId =
        headTid / GROUP_SIZE_QK;

    const int groupLane =
        headTid % GROUP_SIZE_QK;

    const int dStart =
        groupLane * ELEMENTS_PER_THREAD;

    // --------------------------------------------------------
    // 第5步：计算全局内存偏移量
    // --------------------------------------------------------

    const int64_t qOffset =
        (batch * H_Q + qHead) * HEAD_DIM;

    const int64_t kvOffset =
        (batch * H_KV + kvHead) * S * HEAD_DIM;

    // --------------------------------------------------------
    // 第6步：分别加载两个 Q Head
    // --------------------------------------------------------

    if (validHead)
    {
        sQ[headSlot][headTid] =
            __half2float(Q[qOffset + headTid]);
    }
    else
    {
        sQ[headSlot][headTid] = 0.0f;
    }

    __syncthreads();

    // --------------------------------------------------------
    // 第7步：检查 K、V 地址对齐
    // --------------------------------------------------------

    const bool alignedK =
        reinterpret_cast<std::uintptr_t>(K) % 16 == 0;

    const bool alignedV =
        reinterpret_cast<std::uintptr_t>(V) % 16 == 0;

    // --------------------------------------------------------
    // 第8步：初始化各自的 Online Softmax 状态
    // --------------------------------------------------------

    float m = -CUDART_INF_F;
    float l = 0.0f;
    float acc = 0.0f;

    // ========================================================
    // 第9步：遍历当前 Block 负责的 KV Tile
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
        // 第9.1步：协作加载 K、V 到共享内存
        // ----------------------------------------------------

        const int vectorCount =
            validCount * VECTORS_PER_ROW;

        for (int vec = tid;
             vec < vectorCount;
             vec += BLOCK_SIZE)
        {
            const int elementOffset =
                vec * ELEMENTS_PER_THREAD;

            const int64_t globalOffset =
                kvOffset +
                tileStart * HEAD_DIM +
                elementOffset;

            loadVector8(
                K + globalOffset,
                sK + elementOffset,
                alignedK
            );

            loadVector8(
                V + globalOffset,
                sV + elementOffset,
                alignedV
            );
        }

        // 确保两个 Q Head 都能读取完整的有效 KV Tile
        __syncthreads();

        // ----------------------------------------------------
        // 第9.2步：两个 Q Head 独立进行 QK 计算
        // ----------------------------------------------------

        for (int row = groupId;
             row < KV_TILE;
             row += NUM_GROUPS)
        {
            float dot = 0.0f;

            if (row < validCount)
            {
                const int kOffset =
                    row * HEAD_DIM + dStart;

                float kValues[ELEMENTS_PER_THREAD];

                // 从共享内存读取8个FP16元素
                const uint4 packedK =
                    *reinterpret_cast<const uint4*>(
                        sK + kOffset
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

                #pragma unroll
                for (int i = 0;
                     i < ELEMENTS_PER_THREAD;
                     ++i)
                {
                    const float q =
                        sQ[headSlot][dStart + i];

                    const float k =
                        kValues[i];

                    dot = fmaf(q, k, dot);
                }
            }

            // Group 内部求和归约
            dot = groupReduceSum(dot);

            // 两个 Q Head 分别保存自己的 Score
            if (groupLane == 0)
            {
                sReduce[headSlot][row] =
                    (row < validCount)
                    ? dot * scale
                    : -CUDART_INF_F;
            }
        }

        __syncthreads();

        // ----------------------------------------------------
        // 第9.3步：读取各自的 Score
        // ----------------------------------------------------

        const float score =
            sReduce[headSlot][headTid];

        // ----------------------------------------------------
        // 第9.4步：各自计算 Tile 最大值
        // ----------------------------------------------------

        const float tileMax =
            headReduceMax(score, sWarpReduce);

        // ----------------------------------------------------
        // 第9.5步：更新历史最大值
        // ----------------------------------------------------

        const float mNew =
            fmaxf(m, tileMax);

        const float alpha =
            expf(m - mNew);

        // ----------------------------------------------------
        // 第9.6步：计算各自的指数权重
        // ----------------------------------------------------

        float weight = 0.0f;

        if (headTid < validCount)
        {
            weight = expf(score - mNew);
        }

        sWeight[headSlot][headTid] = weight;

        // ----------------------------------------------------
        // 第9.7步：各自计算指数和
        // ----------------------------------------------------

        const float tileSum =
            headReduceSum(weight, sWarpReduce);

        l = alpha * l + tileSum;

        // ----------------------------------------------------
        // 第9.8步：计算 PV
        // 两个 Q Head 读取相同的 sV
        // ----------------------------------------------------

        acc *= alpha;

        for (int j = 0; j < validCount; ++j)
        {
            const int vOffset =
                j * HEAD_DIM + headTid;

            const float value =
                __half2float(sV[vOffset]);

            acc = fmaf(
                sWeight[headSlot][j],
                value,
                acc
            );
        }

        // ----------------------------------------------------
        // 第9.9步：更新历史最大值
        // ----------------------------------------------------

        m = mNew;

        // 防止下一个 Tile 提前覆盖共享内存
        __syncthreads();
    }

    // ========================================================
    // 第10步：分别保存两个 Q Head 的局部结果
    // ========================================================

    if (validHead)
    {
        const int64_t partialId =
            (batch * H_Q + qHead) * SPLIT_KV +
            splitId;

        // 每个 Q Head 保存一个 m 和一个 l
        if (headTid == 0)
        {
            partialM[partialId] = m;
            partialL[partialId] = l;
        }

        // 每个 Q Head 保存64个局部 acc
        const int64_t partialOffset =
            partialId * HEAD_DIM + headTid;

        partialAcc[partialOffset] = acc;
    }
}

// ============================================================
// Kernel 2：Split-KV 局部结果合并
// 与 V3 保持一致
// ============================================================

__global__ void decodeAttentionV5ReduceKernel(
    const float* __restrict__ partialM,
    const float* __restrict__ partialL,
    const float* __restrict__ partialAcc,
    __half* __restrict__ O
)
{
    const int tid = threadIdx.x;
    const int64_t blockId = blockIdx.x;

    const int64_t partialBase =
        blockId * SPLIT_KV;

    const int64_t oOffset =
        blockId * HEAD_DIM;

    float m = -CUDART_INF_F;
    float l = 0.0f;
    float acc = 0.0f;

    // 寻找所有分段的全局最大值
    #pragma unroll
    for (int i = 0; i < SPLIT_KV; ++i)
    {
        const int64_t partialId =
            partialBase + i;

        m = fmaxf(m, partialM[partialId]);
    }

    // 修正并合并所有局部结果
    #pragma unroll
    for (int i = 0; i < SPLIT_KV; ++i)
    {
        const int64_t partialId =
            partialBase + i;

        const float localL =
            partialL[partialId];

        // 跳过空分段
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

        l = fmaf(alpha, localL, l);

        acc = fmaf(alpha, localAcc, acc);
    }

    // 最终归一化
    O[oOffset + tid] =
        __float2half_rn(acc / l);
}

} // namespace

// ============================================================
// Host 接口
// ============================================================

at::Tensor decodeAttentionV5(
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

    const int64_t GROUP_SIZE =
        H_Q / H_KV;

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

    at::Tensor O = at::empty_like(Q);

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
    // 第9步：计算两个 Kernel 的 Grid
    // --------------------------------------------------------

    const int64_t gridSize =
        B * H_KV * groupsPerKV * SPLIT_KV;

    const int64_t reduceGridSize =
        B * H_Q;

    // --------------------------------------------------------
    // 第10步：启动 Kernel 1
    // --------------------------------------------------------

    decodeAttentionV5Kernel<<<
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
    // 第11步：启动 Kernel 2
    // --------------------------------------------------------

    decodeAttentionV5ReduceKernel<<<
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