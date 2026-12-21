#include "operator_utils.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <cstddef>
#include <limits>

namespace minillm::ops {

namespace {

constexpr int HEAD_DIM = 64;

constexpr int MMA_M = 16;
constexpr int MMA_N = 8;
constexpr int MMA_K = 16;

constexpr int WARP_SIZE = 32;
constexpr int WARP_Q_ROWS = 16;
constexpr int GROUP_THREADS = 4;

constexpr int SMEM_HEAD_STRIDE = 72;

constexpr int VECTOR_SIZE = 8;
constexpr int VECTORS_PER_ROW = 8;

constexpr int OUTPUT_FRAGMENTS = HEAD_DIM / MMA_N;
constexpr int QK_STAGES = HEAD_DIM / MMA_K;

constexpr float SOFTMAX_SCALE_LOG2 =
    0.18033688011112042f;

constexpr unsigned int FULL_MASK = 0xffffffffu;


// ============================================================
// 1. Fragment 数据结构
// ============================================================

struct FragmentA {
    uint32_t x[4];
};

struct FragmentB {
    uint32_t x[2];
};

struct FragmentC {
    float x[4];
};


// ============================================================
// 2. Global Memory -> Shared Memory
// ============================================================

__device__ __forceinline__
void copyVector8(
    __half* dst,
    const __half* src,
    bool aligned
) {
    if (aligned) {
        *reinterpret_cast<uint4*>(dst) =
            *reinterpret_cast<const uint4*>(src);
    } else {
        #pragma unroll
        for (int i = 0; i < VECTOR_SIZE; ++i) {
            dst[i] = src[i];
        }
    }
}


__device__ __forceinline__
void clearVector8(__half* dst) {
    *reinterpret_cast<uint4*>(dst) =
        make_uint4(0, 0, 0, 0);
}


__device__ __forceinline__
void copyVector8Async(
    __half* dst,
    const __half* src,
    bool aligned
) {
    if (aligned) {

        const uint32_t smemAddr =
            static_cast<uint32_t>(
                __cvta_generic_to_shared(dst)
            );

        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\n"
            :
            : "r"(smemAddr), "l"(src)
            : "memory"
        );

    } else {

        // 非对齐地址退回标量搬运
        #pragma unroll
        for (int i = 0; i < VECTOR_SIZE; ++i) {
            dst[i] = src[i];
        }
    }
}


__device__ __forceinline__
void commitAsyncGroup() {
    asm volatile(
        "cp.async.commit_group;\n"
        :
        :
        : "memory"
    );
}


__device__ __forceinline__
void waitAsyncGroup() {
    asm volatile(
        "cp.async.wait_group 0;\n"
        :
        :
        : "memory"
    );
}


// ============================================================
// 3. 模板化 KV Tile 搬运
// ============================================================

template<
    int KV_TILE,
    int BLOCK_SIZE
>
__device__ __forceinline__
void prefetchKVTile(
    __half* sK,
    __half* sV,
    const __half* K,
    const __half* V,
    int kvStart,
    int seqLen,
    bool kAligned,
    bool vAligned,
    int tid
) {
    constexpr int TOTAL_VECTORS =
        KV_TILE * VECTORS_PER_ROW;

    for (
        int vectorId = tid;
        vectorId < TOTAL_VECTORS;
        vectorId += BLOCK_SIZE
    ) {
        const int row =
            vectorId / VECTORS_PER_ROW;

        const int col =
            (vectorId % VECTORS_PER_ROW) *
            VECTOR_SIZE;

        const int globalRow = kvStart + row;

        __half* dstK =
            sK + row * SMEM_HEAD_STRIDE + col;

        __half* dstV =
            sV + row * SMEM_HEAD_STRIDE + col;

        if (globalRow < seqLen) {

            const int64_t offset =
                static_cast<int64_t>(globalRow) *
                HEAD_DIM + col;

            copyVector8Async(
                dstK,
                K + offset,
                kAligned
            );

            copyVector8Async(
                dstV,
                V + offset,
                vAligned
            );

        } else {

            clearVector8(dstK);
            clearVector8(dstV);
        }
    }

    commitAsyncGroup();
}


// ============================================================
// 4. LDMATRIX：加载 A Fragment
// ============================================================

__device__ __forceinline__
FragmentA loadFragmentA(
    const __half* smem,
    int laneId
) {
    FragmentA frag;

    const int row = laneId % 16;
    const int col = (laneId / 16) * 8;

    const __half* ptr =
        smem + row * SMEM_HEAD_STRIDE + col;

    const uint32_t smemAddr =
        static_cast<uint32_t>(
            __cvta_generic_to_shared(ptr)
        );

    // 左上、左下、右上、右下

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0, %1, %2, %3}, [%4];\n"

        : "=r"(frag.x[0]),
          "=r"(frag.x[1]),
          "=r"(frag.x[2]),
          "=r"(frag.x[3])

        : "r"(smemAddr)

        : "memory"
    );

    return frag;
}


// ============================================================
// 5. LDMATRIX：加载 QK^T 的 B Fragment
// ============================================================

__device__ __forceinline__
FragmentB loadFragmentBK(
    const __half* smem,
    int laneId
) {
    FragmentB frag;

    const int row = laneId % 8;
    const int col = ((laneId % 16) / 8) * 8;

    const __half* ptr =
        smem + row * SMEM_HEAD_STRIDE + col;

    const uint32_t smemAddr =
        static_cast<uint32_t>(
            __cvta_generic_to_shared(ptr)
        );

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 "
        "{%0, %1}, [%2];\n"

        : "=r"(frag.x[0]),
          "=r"(frag.x[1])

        : "r"(smemAddr)

        : "memory"
    );

    return frag;
}


// ============================================================
// 6. LDMATRIX：加载 PV 的 B Fragment
// ============================================================

__device__ __forceinline__
FragmentB loadFragmentBV(
    const __half* smem,
    int laneId
) {
    FragmentB frag;

    const int row = laneId % 16;

    const __half* ptr =
        smem + row * SMEM_HEAD_STRIDE;

    const uint32_t smemAddr =
        static_cast<uint32_t>(
            __cvta_generic_to_shared(ptr)
        );

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 "
        "{%0, %1}, [%2];\n"

        : "=r"(frag.x[0]),
          "=r"(frag.x[1])

        : "r"(smemAddr)

        : "memory"
    );

    return frag;
}


// ============================================================
// 7. MMA Tensor Core 计算
// ============================================================

__device__ __forceinline__
void mmaSync(
    FragmentC& c,
    const FragmentA& a,
    const FragmentB& b
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col."
        "f32.f16.f16.f32 "

        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"

        : "+f"(c.x[0]),
          "+f"(c.x[1]),
          "+f"(c.x[2]),
          "+f"(c.x[3])

        : "r"(a.x[0]),
          "r"(a.x[1]),
          "r"(a.x[2]),
          "r"(a.x[3]),
          "r"(b.x[0]),
          "r"(b.x[1])
    );
}


__device__ __forceinline__
void clearFragmentC(FragmentC& frag) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        frag.x[i] = 0.0f;
    }
}


// ============================================================
// 8. 四线程子组归约
// ============================================================

__device__ __forceinline__
float groupReduceMax(float value) {

    #pragma unroll
    for (
        int offset = GROUP_THREADS / 2;
        offset > 0;
        offset /= 2
    ) {
        value = fmaxf(
            value,
            __shfl_xor_sync(
                FULL_MASK,
                value,
                offset,
                GROUP_THREADS
            )
        );
    }

    return value;
}


__device__ __forceinline__
float groupReduceSum(float value) {

    #pragma unroll
    for (
        int offset = GROUP_THREADS / 2;
        offset > 0;
        offset /= 2
    ) {
        value += __shfl_xor_sync(
            FULL_MASK,
            value,
            offset,
            GROUP_THREADS
        );
    }

    return value;
}


// ============================================================
// 9. 指数计算
// ============================================================

__device__ __forceinline__
float fastExp2(float value) {

    float result;

    asm(
        "ex2.approx.ftz.f32 %0, %1;\n"

        : "=f"(result)

        : "f"(value)
    );

    return result;
}


// ============================================================
// 10. FP32 -> FP16x2 打包
// ============================================================

__device__ __forceinline__
uint32_t packHalf2(
    float value0,
    float value1
) {
    uint32_t result;

    asm(
        "cvt.rn.f16x2.f32 %0, %1, %2;\n"

        : "=r"(result)

        : "f"(value1),
          "f"(value0)
    );

    return result;
}


// ============================================================
// 11. Score Fragment -> PV A Fragment
// ============================================================

__device__ __forceinline__
FragmentA packProbabilityFragment(
    const FragmentC& left,
    const FragmentC& right
) {
    FragmentA frag;

    frag.x[0] = packHalf2(
        left.x[0],
        left.x[1]
    );

    frag.x[1] = packHalf2(
        left.x[2],
        left.x[3]
    );

    frag.x[2] = packHalf2(
        right.x[0],
        right.x[1]
    );

    frag.x[3] = packHalf2(
        right.x[2],
        right.x[3]
    );

    return frag;
}


// ============================================================
// 12. 模板化 Prefill Attention Kernel
// ============================================================

template<
    int WARPS_PER_BLOCK,
    int KV_TILE,
    int BUFFER_COUNT
>
__global__
void prefillAttentionTuneKernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ O,
    int seqLen,
    int numQHeads,
    int numKVHeads,
    int gqaGroupSize,
    bool causal
) {
    // --------------------------------------------------------
    // 12.1 编译期参数
    // --------------------------------------------------------

    static_assert(
        WARPS_PER_BLOCK == 1 ||
        WARPS_PER_BLOCK == 2 ||
        WARPS_PER_BLOCK == 4 ||
        WARPS_PER_BLOCK == 8,
        "Unsupported warp count"
    );

    static_assert(
        KV_TILE == 16 ||
        KV_TILE == 32 ||
        KV_TILE == 64,
        "Unsupported KV_TILE"
    );

    static_assert(
        BUFFER_COUNT == 1 ||
        BUFFER_COUNT == 2,
        "Unsupported buffer count"
    );

    constexpr int Q_TILE =
        WARPS_PER_BLOCK * WARP_Q_ROWS;

    constexpr int BLOCK_SIZE =
        WARPS_PER_BLOCK * WARP_SIZE;

    constexpr int SCORE_FRAGMENTS =
        KV_TILE / MMA_N;

    constexpr int PV_STAGES =
        KV_TILE / MMA_K;


    // --------------------------------------------------------
    // 12.2 线程映射
    // --------------------------------------------------------

    const int tid = threadIdx.x;

    const int warpId = tid / WARP_SIZE;
    const int laneId = tid % WARP_SIZE;

    const int groupId = laneId / GROUP_THREADS;
    const int threadId = laneId % GROUP_THREADS;

    const int qTileId = blockIdx.x;
    const int qHead = blockIdx.y;
    const int batchId = blockIdx.z;

    const int kvHead =
        qHead / gqaGroupSize;

    const int qStart =
        qTileId * Q_TILE;

    const int warpQStart =
        warpId * WARP_Q_ROWS;

    const int warpQBegin =
        qStart + warpQStart;

    const int warpQEnd =
        warpQBegin + WARP_Q_ROWS;

    const int validWarpQEnd =
        min(warpQEnd, seqLen);

    const int qRow0 =
        warpQBegin + groupId;

    const int qRow1 =
        qRow0 + 8;

    const bool qRow0Valid =
        qRow0 < seqLen;

    const bool qRow1Valid =
        qRow1 < seqLen;

    const bool warpQFull =
        warpQEnd <= seqLen;

    const bool warpQValid =
        warpQBegin < seqLen;


    // --------------------------------------------------------
    // 12.3 BHSD 张量地址
    // --------------------------------------------------------

    const int64_t qHeadOffset =
        (
            static_cast<int64_t>(batchId) *
            numQHeads + qHead
        ) * seqLen * HEAD_DIM;

    const int64_t kvHeadOffset =
        (
            static_cast<int64_t>(batchId) *
            numKVHeads + kvHead
        ) * seqLen * HEAD_DIM;

    const __half* qPtr = Q + qHeadOffset;
    const __half* kPtr = K + kvHeadOffset;
    const __half* vPtr = V + kvHeadOffset;

    __half* oPtr = O + qHeadOffset;

    const bool qAligned =
        (reinterpret_cast<uintptr_t>(qPtr) % 16) == 0;

    const bool kAligned =
        (reinterpret_cast<uintptr_t>(kPtr) % 16) == 0;

    const bool vAligned =
        (reinterpret_cast<uintptr_t>(vPtr) % 16) == 0;


    // --------------------------------------------------------
    // 12.4 模板化共享内存
    // --------------------------------------------------------

    __shared__ __align__(32)
        __half sQ[Q_TILE][SMEM_HEAD_STRIDE];

    __shared__ __align__(32)
        __half sK[BUFFER_COUNT][KV_TILE][SMEM_HEAD_STRIDE];

    __shared__ __align__(32)
        __half sV[BUFFER_COUNT][KV_TILE][SMEM_HEAD_STRIDE];


    // --------------------------------------------------------
    // 12.5 加载 Q Tile
    // --------------------------------------------------------

    constexpr int Q_TOTAL_VECTORS =
        Q_TILE * VECTORS_PER_ROW;

    for (
        int vectorId = tid;
        vectorId < Q_TOTAL_VECTORS;
        vectorId += BLOCK_SIZE
    ) {
        const int row =
            vectorId / VECTORS_PER_ROW;

        const int col =
            (vectorId % VECTORS_PER_ROW) *
            VECTOR_SIZE;

        const int globalRow =
            qStart + row;

        __half* dst = &sQ[row][col];

        if (globalRow < seqLen) {

            const int64_t offset =
                static_cast<int64_t>(globalRow) *
                HEAD_DIM + col;

            copyVector8(
                dst,
                qPtr + offset,
                qAligned
            );

        } else {

            clearVector8(dst);
        }
    }


    // --------------------------------------------------------
    // 12.6 Online Softmax 初始化
    // --------------------------------------------------------

    float m0 = -CUDART_INF_F;
    float m1 = -CUDART_INF_F;

    float l0 = 0.0f;
    float l1 = 0.0f;

    FragmentC output[OUTPUT_FRAGMENTS];

    #pragma unroll
    for (int n = 0; n < OUTPUT_FRAGMENTS; ++n) {
        clearFragmentC(output[n]);
    }


    // --------------------------------------------------------
    // 12.7 确定 KV Tile 数量
    // --------------------------------------------------------

    int kvTileCount =
        (seqLen + KV_TILE - 1) / KV_TILE;

    if (causal) {

        const int qEnd =
            min(qStart + Q_TILE, seqLen);

        const int causalTileCount =
            (qEnd + KV_TILE - 1) / KV_TILE;

        kvTileCount =
            min(kvTileCount, causalTileCount);
    }


    // --------------------------------------------------------
    // 12.8 加载第一个 KV Tile
    // --------------------------------------------------------

    prefetchKVTile<KV_TILE, BLOCK_SIZE>(
        &sK[0][0][0],
        &sV[0][0][0],
        kPtr,
        vPtr,
        0,
        seqLen,
        kAligned,
        vAligned,
        tid
    );

    waitAsyncGroup();

    __syncthreads();


    // --------------------------------------------------------
    // 12.9 Attention 主循环
    // --------------------------------------------------------

    for (
        int kvTileId = 0;
        kvTileId < kvTileCount;
        ++kvTileId
    ) {
        const int bufferId =
            kvTileId % BUFFER_COUNT;

        const int kvStart =
            kvTileId * KV_TILE;

        const int kvEnd =
            kvStart + KV_TILE;


        // ====================================================
        // A. 双缓冲异步预取
        // ====================================================

        if constexpr (BUFFER_COUNT == 2) {

            const int nextBufferId =
                (kvTileId + 1) % BUFFER_COUNT;

            if (kvTileId + 1 < kvTileCount) {

                prefetchKVTile<KV_TILE, BLOCK_SIZE>(
                    &sK[nextBufferId][0][0],
                    &sV[nextBufferId][0][0],
                    kPtr,
                    vPtr,
                    kvStart + KV_TILE,
                    seqLen,
                    kAligned,
                    vAligned,
                    tid
                );
            }
        }


        // ====================================================
        // B. 跳过完全无效的 Warp
        // ====================================================

        const bool warpHasWork =
            warpQValid &&
            (!causal || kvStart < validWarpQEnd);

        if (warpHasWork) {

            // ================================================
            // C. 完全有效 Tile 判断
            // ================================================

            const bool kvFull =
                kvEnd <= seqLen;

            const bool fullTile =
                warpQFull &&
                kvFull &&
                (
                    !causal ||
                    kvEnd - 1 <= warpQBegin
                );


            // ================================================
            // D. QK^T
            // ================================================

            FragmentC score[SCORE_FRAGMENTS];

            #pragma unroll
            for (
                int n = 0;
                n < SCORE_FRAGMENTS;
                ++n
            ) {
                clearFragmentC(score[n]);
            }

            #pragma unroll
            for (
                int k = 0;
                k < QK_STAGES;
                ++k
            ) {
                const FragmentA fragQ =
                    loadFragmentA(
                        &sQ[warpQStart][k * MMA_K],
                        laneId
                    );

                #pragma unroll
                for (
                    int n = 0;
                    n < SCORE_FRAGMENTS;
                    ++n
                ) {
                    const FragmentB fragK =
                        loadFragmentBK(
                            &sK[bufferId]
                               [n * MMA_N]
                               [k * MMA_K],
                            laneId
                        );

                    mmaSync(
                        score[n],
                        fragQ,
                        fragK
                    );
                }
            }


            // ================================================
            // E. Scale + Causal Mask
            // ================================================

            float localMax0 = -CUDART_INF_F;
            float localMax1 = -CUDART_INF_F;

            if (fullTile) {

                // 完全有效 Tile 快速路径

                #pragma unroll
                for (
                    int n = 0;
                    n < SCORE_FRAGMENTS;
                    ++n
                ) {
                    score[n].x[0] *= SOFTMAX_SCALE_LOG2;
                    score[n].x[1] *= SOFTMAX_SCALE_LOG2;
                    score[n].x[2] *= SOFTMAX_SCALE_LOG2;
                    score[n].x[3] *= SOFTMAX_SCALE_LOG2;

                    localMax0 = fmaxf(
                        localMax0,
                        fmaxf(
                            score[n].x[0],
                            score[n].x[1]
                        )
                    );

                    localMax1 = fmaxf(
                        localMax1,
                        fmaxf(
                            score[n].x[2],
                            score[n].x[3]
                        )
                    );
                }

            } else {

                // 边界 Tile 保留逐元素 Mask

                #pragma unroll
                for (
                    int n = 0;
                    n < SCORE_FRAGMENTS;
                    ++n
                ) {
                    const int kvCol0 =
                        kvStart +
                        n * MMA_N +
                        threadId * 2;

                    const int kvCol1 =
                        kvCol0 + 1;

                    const bool kvCol0Valid =
                        kvCol0 < seqLen;

                    const bool kvCol1Valid =
                        kvCol1 < seqLen;

                    const bool valid00 =
                        qRow0Valid &&
                        kvCol0Valid &&
                        (!causal || kvCol0 <= qRow0);

                    const bool valid01 =
                        qRow0Valid &&
                        kvCol1Valid &&
                        (!causal || kvCol1 <= qRow0);

                    const bool valid10 =
                        qRow1Valid &&
                        kvCol0Valid &&
                        (!causal || kvCol0 <= qRow1);

                    const bool valid11 =
                        qRow1Valid &&
                        kvCol1Valid &&
                        (!causal || kvCol1 <= qRow1);

                    score[n].x[0] =
                        valid00
                        ? score[n].x[0] * SOFTMAX_SCALE_LOG2
                        : -CUDART_INF_F;

                    score[n].x[1] =
                        valid01
                        ? score[n].x[1] * SOFTMAX_SCALE_LOG2
                        : -CUDART_INF_F;

                    score[n].x[2] =
                        valid10
                        ? score[n].x[2] * SOFTMAX_SCALE_LOG2
                        : -CUDART_INF_F;

                    score[n].x[3] =
                        valid11
                        ? score[n].x[3] * SOFTMAX_SCALE_LOG2
                        : -CUDART_INF_F;

                    localMax0 = fmaxf(
                        localMax0,
                        fmaxf(
                            score[n].x[0],
                            score[n].x[1]
                        )
                    );

                    localMax1 = fmaxf(
                        localMax1,
                        fmaxf(
                            score[n].x[2],
                            score[n].x[3]
                        )
                    );
                }
            }


            // ================================================
            // F. Online Softmax 最大值更新
            // ================================================

            const float tileMax0 =
                groupReduceMax(localMax0);

            const float tileMax1 =
                groupReduceMax(localMax1);

            const float newM0 =
                fmaxf(m0, tileMax0);

            const float newM1 =
                fmaxf(m1, tileMax1);

            float safeM0 = newM0;
            float safeM1 = newM1;

            if (!fullTile) {

                safeM0 =
                    (newM0 == -CUDART_INF_F)
                    ? 0.0f
                    : newM0;

                safeM1 =
                    (newM1 == -CUDART_INF_F)
                    ? 0.0f
                    : newM1;
            }

            const float alpha0 =
                fastExp2(m0 - safeM0);

            const float alpha1 =
                fastExp2(m1 - safeM1);


            // ================================================
            // G. 指数计算与分母更新
            // ================================================

            float localSum0 = 0.0f;
            float localSum1 = 0.0f;

            #pragma unroll
            for (
                int n = 0;
                n < SCORE_FRAGMENTS;
                ++n
            ) {
                score[n].x[0] =
                    fastExp2(score[n].x[0] - safeM0);

                score[n].x[1] =
                    fastExp2(score[n].x[1] - safeM0);

                score[n].x[2] =
                    fastExp2(score[n].x[2] - safeM1);

                score[n].x[3] =
                    fastExp2(score[n].x[3] - safeM1);

                localSum0 +=
                    score[n].x[0] +
                    score[n].x[1];

                localSum1 +=
                    score[n].x[2] +
                    score[n].x[3];
            }

            const float tileSum0 =
                groupReduceSum(localSum0);

            const float tileSum1 =
                groupReduceSum(localSum1);

            l0 = fmaf(alpha0, l0, tileSum0);
            l1 = fmaf(alpha1, l1, tileSum1);

            m0 = newM0;
            m1 = newM1;


            // ================================================
            // H. Probability Fragment 打包
            // ================================================

            FragmentA probability[PV_STAGES];

            #pragma unroll
            for (
                int k = 0;
                k < PV_STAGES;
                ++k
            ) {
                probability[k] =
                    packProbabilityFragment(
                        score[k * 2],
                        score[k * 2 + 1]
                    );
            }


            // ================================================
            // I. 缩放历史输出
            // ================================================

            #pragma unroll
            for (
                int n = 0;
                n < OUTPUT_FRAGMENTS;
                ++n
            ) {
                output[n].x[0] *= alpha0;
                output[n].x[1] *= alpha0;

                output[n].x[2] *= alpha1;
                output[n].x[3] *= alpha1;
            }


            // ================================================
            // J. PV 计算
            // ================================================

            #pragma unroll
            for (
                int k = 0;
                k < PV_STAGES;
                ++k
            ) {
                #pragma unroll
                for (
                    int n = 0;
                    n < OUTPUT_FRAGMENTS;
                    ++n
                ) {
                    const FragmentB fragV =
                        loadFragmentBV(
                            &sV[bufferId]
                               [k * MMA_K]
                               [n * MMA_N],
                            laneId
                        );

                    mmaSync(
                        output[n],
                        probability[k],
                        fragV
                    );
                }
            }
        }


        // ====================================================
        // K. 模板化缓冲区切换
        // ====================================================

        if (kvTileId + 1 < kvTileCount) {

            if constexpr (BUFFER_COUNT == 2) {

                // 双缓冲：
                // 等待下一 Tile 搬运完成
                // 同时保证当前 Tile 已读取完毕

                waitAsyncGroup();

                __syncthreads();

            } else {

                // 单缓冲：
                // 必须先保证所有 Warp 已经完成
                // 当前共享内存数据的读取

                __syncthreads();

                prefetchKVTile<KV_TILE, BLOCK_SIZE>(
                    &sK[0][0][0],
                    &sV[0][0][0],
                    kPtr,
                    vPtr,
                    kvStart + KV_TILE,
                    seqLen,
                    kAligned,
                    vAligned,
                    tid
                );

                waitAsyncGroup();

                // 确保下一 Tile 已全部加载完成

                __syncthreads();
            }
        }
    }


    // --------------------------------------------------------
    // 12.10 最终归一化
    // --------------------------------------------------------

    const float invL0 =
        (l0 > 0.0f)
        ? 1.0f / l0
        : 0.0f;

    const float invL1 =
        (l1 > 0.0f)
        ? 1.0f / l1
        : 0.0f;


    // --------------------------------------------------------
    // 12.11 输出写回 Global Memory
    // --------------------------------------------------------

    #pragma unroll
    for (
        int n = 0;
        n < OUTPUT_FRAGMENTS;
        ++n
    ) {
        const int col0 =
            n * MMA_N + threadId * 2;

        const int col1 =
            col0 + 1;

        if (qRow0Valid) {

            const int64_t offset =
                static_cast<int64_t>(qRow0) *
                HEAD_DIM;

            oPtr[offset + col0] =
                __float2half_rn(
                    output[n].x[0] * invL0
                );

            oPtr[offset + col1] =
                __float2half_rn(
                    output[n].x[1] * invL0
                );
        }

        if (qRow1Valid) {

            const int64_t offset =
                static_cast<int64_t>(qRow1) *
                HEAD_DIM;

            oPtr[offset + col0] =
                __float2half_rn(
                    output[n].x[2] * invL1
                );

            oPtr[offset + col1] =
                __float2half_rn(
                    output[n].x[3] * invL1
                );
        }
    }
}


// ============================================================
// 13. 模板化 Kernel Launch
// ============================================================

template<
    int WARPS_PER_BLOCK,
    int KV_TILE,
    int BUFFER_COUNT
>
void launchTuneKernel(
    const __half* Q,
    const __half* K,
    const __half* V,
    __half* O,
    int batchSize,
    int numQHeads,
    int numKVHeads,
    int seqLen,
    int gqaGroupSize,
    bool causal,
    cudaStream_t stream
) {
    constexpr int Q_TILE =
        WARPS_PER_BLOCK * WARP_Q_ROWS;

    constexpr int BLOCK_SIZE =
        WARPS_PER_BLOCK * WARP_SIZE;

    const int qTileCount =
        (seqLen + Q_TILE - 1) / Q_TILE;

    const dim3 grid(
        qTileCount,
        numQHeads,
        batchSize
    );

    const dim3 block(BLOCK_SIZE);

    prefillAttentionTuneKernel<
        WARPS_PER_BLOCK,
        KV_TILE,
        BUFFER_COUNT
    ><<<grid, block, 0, stream>>>(
        Q,
        K,
        V,
        O,
        seqLen,
        numQHeads,
        numKVHeads,
        gqaGroupSize,
        causal
    );
}

constexpr int64_t CONFIG_A = 0;

// 配置 C：Q32 / KV32 / W2 / B2
constexpr int64_t CONFIG_C = 2;

// 配置 D：Q32 / KV16 / W2 / B2
constexpr int64_t CONFIG_D = 3;

// 配置 E：Q64 / KV16 / W4 / B2
constexpr int64_t CONFIG_E = 4;


// ============================================================
// 3. Qwen2.5-0.5B Attention 参数
// ============================================================

constexpr int TARGET_BATCH_SIZE = 1;
constexpr int TARGET_Q_HEADS = 14;
constexpr int TARGET_KV_HEADS = 2;
constexpr int TARGET_HEAD_DIM = 64;


// ============================================================
// 4. Shape Dispatch（形状分发）
// ============================================================

int64_t selectPrefillConfig(
    const Tensor& Q,
    const Tensor& K,
    bool causal
) {
    // 非法维度交由 Tune 接口统一检查

    if (Q.ndim() != 4 || K.ndim() != 4) {
        return CONFIG_A;
    }

    // Non-Causal Attention 使用通用配置

    if (!causal) {
        return CONFIG_A;
    }

    const int64_t batchSize = Q.shape()[0];
    const int64_t numQHeads = Q.shape()[1];
    const int64_t numKVHeads = K.shape()[1];
    const int64_t seqLen = Q.shape()[2];
    const int64_t headDim = Q.shape()[3];

    // 非目标模型形状使用通用配置

    if (
        batchSize != TARGET_BATCH_SIZE ||
        numQHeads != TARGET_Q_HEADS ||
        numKVHeads != TARGET_KV_HEADS ||
        headDim != TARGET_HEAD_DIM
    ) {
        return CONFIG_A;
    }

    if (seqLen <= 0) {
        return CONFIG_A;
    }


    // --------------------------------------------------------
    // 4.1 极短序列及 S=32
    //
    // Q_TILE = 64
    // KV_TILE = 16
    // WARPS = 4
    // --------------------------------------------------------

    if (seqLen <= 16 || seqLen == 32) {
        return CONFIG_E;
    }


    // --------------------------------------------------------
    // 4.2 短序列
    //
    // Q_TILE = 32
    // KV_TILE = 16
    // WARPS = 2
    // --------------------------------------------------------

    if (seqLen >= 33 && seqLen <= 64) {
        return CONFIG_D;
    }


    // --------------------------------------------------------
    // 4.3 特定中等序列
    //
    // Q_TILE = 32
    // KV_TILE = 32
    // WARPS = 2
    //
    // 仅保留已经验证具有性能收益的形状
    // --------------------------------------------------------

    if (seqLen == 384 || seqLen == 512) {
        return CONFIG_C;
    }


    // --------------------------------------------------------
    // 4.4 通用配置
    //
    // Q_TILE = 64
    // KV_TILE = 32
    // WARPS = 4
    // --------------------------------------------------------

    return CONFIG_A;
}

} // namespace

// 原生 Prefill Attention 接口
void prefillAttention(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    Tensor& O,
    bool causal,
    const CudaContext& context
)
{
    // 检查设备与连续存储布局
    detail::checkTensor(Q, context);
    detail::checkTensor(K, context);
    detail::checkTensor(V, context);
    detail::checkTensor(O, context);

    // 当前 Kernel 仅支持 FP16
    detail::require(
        Q.dtype() == DType::FP16 &&
        K.dtype() == DType::FP16 &&
        V.dtype() == DType::FP16 &&
        O.dtype() == DType::FP16,
        "Prefill Attention requires FP16 tensors"
    );

    // 检查 BHSD 四维布局
    detail::require(
        Q.ndim() == 4 &&
        K.ndim() == 4 &&
        V.ndim() == 4 &&
        O.ndim() == 4,
        "Expected BHSD tensors"
    );

    // 检查 K、V 与输出形状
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
        Q.shape()[2] == K.shape()[2],
        "Prefill sequence lengths must match"
    );

    detail::require(
        Q.shape()[3] == HEAD_DIM &&
        K.shape()[3] == HEAD_DIM,
        "Head dimension must be 64"
    );

    // 检查输入输出是否共享对象
    detail::require(
        &O != &Q &&
        &O != &K &&
        &O != &V,
        "Prefill Attention output alias is unsupported"
    );

    const int64_t batchSize64 = Q.shape()[0];
    const int64_t numQHeads64 = Q.shape()[1];
    const int64_t numKVHeads64 = K.shape()[1];
    const int64_t seqLen64 = Q.shape()[2];

    // 保留原版对正数维度的要求
    detail::require(
        batchSize64 > 0 &&
        numQHeads64 > 0 &&
        numKVHeads64 > 0 &&
        seqLen64 > 0,
        "Tensor dimensions must be positive"
    );

    // 检查 GQA 分组关系
    detail::require(
        numQHeads64 % numKVHeads64 == 0,
        "Q heads must be divisible by KV heads"
    );

    detail::require(
        batchSize64 <= 65535 &&
        numQHeads64 <= 65535,
        "Grid dimensions exceed kernel limits"
    );

    detail::require(
        seqLen64 <=
        std::numeric_limits<int>::max() - 128,
        "Sequence length is too large"
    );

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

    // 获取自研 CUDA Context 的 Stream
    ScopedCudaDevice guard(
        context.device().index()
    );

    cudaStream_t stream = context.stream();

    // 获取数据指针
    const __half* qPtr =
        detail::dataPtr<__half>(Q);

    const __half* kPtr =
        detail::dataPtr<__half>(K);

    const __half* vPtr =
        detail::dataPtr<__half>(V);

    __half* oPtr =
        detail::dataPtr<__half>(O);

    // 根据原版规则自动选择配置
    const int64_t configId =
        selectPrefillConfig(Q, K, causal);

    switch (configId)
    {
        // 配置 A：Q64 / KV32 / W4 / B2
        case CONFIG_A:

            launchTuneKernel<4, 32, 2>(
                qPtr, kPtr, vPtr, oPtr,
                batchSize, numQHeads, numKVHeads,
                seqLen, gqaGroupSize,
                causal, stream
            );

            break;

        // 配置 C：Q32 / KV32 / W2 / B2
        case CONFIG_C:

            launchTuneKernel<2, 32, 2>(
                qPtr, kPtr, vPtr, oPtr,
                batchSize, numQHeads, numKVHeads,
                seqLen, gqaGroupSize,
                causal, stream
            );

            break;

        // 配置 D：Q32 / KV16 / W2 / B2
        case CONFIG_D:

            launchTuneKernel<2, 16, 2>(
                qPtr, kPtr, vPtr, oPtr,
                batchSize, numQHeads, numKVHeads,
                seqLen, gqaGroupSize,
                causal, stream
            );

            break;

        // 配置 E：Q64 / KV16 / W4 / B2
        case CONFIG_E:

            launchTuneKernel<4, 16, 2>(
                qPtr, kPtr, vPtr, oPtr,
                batchSize, numQHeads, numKVHeads,
                seqLen, gqaGroupSize,
                causal, stream
            );

            break;

        default:

            detail::require(
                false,
                "Invalid Prefill Attention config"
            );
    }

    CUDA_CHECK(cudaGetLastError());
}

} // namespace minillm::ops
