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
    const int64_t kvOffset = (batch * H_KV + kvHead) * S * HEAD_DIM;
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

at::Tensor decodeAttentionV2(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V
)
{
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

    // 获取矩阵维度
    const int64_t B = Q.size(0);
    const int64_t H_Q = Q.size(1);
    const int64_t H_KV = K.size(1);
    const int64_t S = K.size(2);
    const int64_t D = Q.size(3);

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
        B <= std::numeric_limits<int>::max() / H_Q,
        "Grid size exceeds supported range"
    );

    // 计算 GQA Group Size
    const int64_t GROUP_SIZE = H_Q / H_KV;

    // 设置 CUDA Device 和 Stream
    const c10::cuda::CUDAGuard deviceGuard(Q.device());

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            Q.get_device()
        ).stream();

    // 创建输出 Tensor
    at::Tensor O = at::empty_like(Q);

    // 获取设备指针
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

    // 计算 Scale
    const float scale =
        1.0f / std::sqrt(static_cast<float>(D));

    // 设置 Grid
    const int64_t gridSize = B * H_Q;

    // 启动 Kernel
    decodeAttentionV2Kernel<<<
        static_cast<int>(gridSize),
        BLOCK_SIZE,
        0,
        stream
    >>>(
        QPtr,
        KPtr,
        VPtr,
        OPtr,
        H_Q,
        H_KV,
        S,
        GROUP_SIZE,
        scale
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return O;
}

