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
constexpr int BLOCK_SIZE = 64;
constexpr int KV_TILE = 64;
__global__ void decodeAttentionV1Kernel(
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
    __shared__ float sReduce[BLOCK_SIZE];
    // --------------------------------------------------------
    // 第1步：Block 与 GQA Head 映射
    // --------------------------------------------------------
    const int tid = threadIdx.x;
    const int64_t blockId = blockIdx.x;
    // 当前 Block 负责的 Q Head
    const int64_t qHead = blockId % H_Q;
    const int64_t batch = blockId / H_Q;
    const int64_t kvHead = qHead / GROUP_SIZE;
    // --------------------------------------------------------
    // 第2步：计算全局内存偏移量
    // --------------------------------------------------------
    // Decode 阶段每个 Q Head 只有一行
    // O 与 Q 布局相同，因此共用 qOffset
    const int64_t qOffset = (batch * H_Q + qHead) * HEAD_DIM;
    // K 和 V 布局相同，因此共用 kvOffset
    const int64_t kvOffset = (batch * H_KV + kvHead) * S * HEAD_DIM;
    // --------------------------------------------------------
    // 第3步：加载当前 Q 行
    // --------------------------------------------------------
    sQ[tid] = __half2float(Q[qOffset + tid]);
    __syncthreads();
    // --------------------------------------------------------
    // 第4步：初始化 Online Softmax 状态
    // --------------------------------------------------------
    float m = -CUDART_INF_F;
    float l = 0.0f;
    float acc = 0.0f;
    // --------------------------------------------------------
    // 第5步：确定有效 KV 行范围
    // --------------------------------------------------------

    // Decode 阶段的 KV Cache 不包含未来 Token
    // 因此所有 KV 行都有效
    const int64_t kvEnd = S;
    // ========================================================
    // 第6步：循环遍历所有 KV Tile
    // ========================================================
    for(int64_t tileStart = 0;tileStart < kvEnd;tileStart += KV_TILE)
    {
        const int64_t kvRow = tileStart + tid;
        // 处理最后一个 Tile 不足64行的情况
        const int validCount = (kvEnd - tileStart < KV_TILE) ? static_cast<int>(kvEnd - tileStart) : KV_TILE;
        float score = -CUDART_INF_F;
        if(kvRow < kvEnd)
        {
            const int64_t kOffset = kvOffset + kvRow * HEAD_DIM;
            float dot = 0.0f;
            for(int d = 0;d < HEAD_DIM;d++)
            {
                const float q = sQ[d];
                const float k = __half2float(K[kOffset + d]);
                dot = fmaf(q,k,dot);
            }
            score = dot * scale;
        }
        sReduce[tid] = score;
        __syncthreads();
        for(int stride = BLOCK_SIZE / 2;stride > 0;stride /= 2)
        {
            if(tid < stride)
            {
                sReduce[tid] = fmaxf(sReduce[tid + stride],sReduce[tid]);
            }
            __syncthreads();
        }
        const float tileMax = sReduce[0];
        // 保证所有线程完成 tileMax 的读取
        // 然后才能复用 sReduce
        __syncthreads();
        const float mNew = fmaxf(m,tileMax);
        const float alpha = expf(m - mNew);
        float weight = 0.0f;
        if(kvRow < kvEnd)
        {
            weight = expf(score - mNew);
        }
        sWeight[tid] = weight;
        sReduce[tid] = weight;
        __syncthreads();
        for(int stride = BLOCK_SIZE / 2;stride > 0;stride /= 2)
        {
            if(tid < stride)
            {
                sReduce[tid] += sReduce[tid + stride];
            }
            __syncthreads();
        }
        const float tileSum = sReduce[0];
        l = alpha * l + tileSum;
        acc *= alpha;
        for(int j = 0;j < validCount;j++)
        {
            const int64_t vRow = tileStart + j;
            const int64_t vOffset = kvOffset + vRow * HEAD_DIM + tid;
            const float value = __half2float(V[vOffset]);
            acc = fmaf(sWeight[j],value,acc);
        }
        m = mNew;
        __syncthreads();
    }
    // --------------------------------------------------------
    // 第7步：最终归一化并写回输出
    // --------------------------------------------------------
    O[qOffset + tid] = __float2half_rn(acc / l);
}
at::Tensor decodeAttentionV1(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V
)
{
    // --------------------------------------------------------
    // 第1步：检查输入 Tensor
    // --------------------------------------------------------
    TORCH_CHECK(
        Q.is_cuda() && K.is_cuda() && V.is_cuda(),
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
        B <= std::numeric_limits<int>::max() / H_Q,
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
    // 第6步：创建输出 Tensor
    // --------------------------------------------------------
    at::Tensor O = at::empty_like(Q);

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

    // --------------------------------------------------------
    // 第8步：计算 Scale
    // --------------------------------------------------------
    const float scale =
        1.0f / std::sqrt(static_cast<float>(D));

    // --------------------------------------------------------
    // 第9步：设置 Grid 和 Block
    // --------------------------------------------------------
    const int64_t gridSize = B * H_Q;

    // --------------------------------------------------------
    // 第10步：启动 Kernel
    // --------------------------------------------------------
    decodeAttentionV1Kernel<<<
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