#include "operator_utils.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace minillm::ops {

namespace {

constexpr int WM = 16;
constexpr int WN = 8;
constexpr int WK = 16;

constexpr int WARP_SIZE = 32;
constexpr int VEC = 8;

constexpr int SWIZZLE_SIZE = 8;
constexpr int SHARED_COLS = 64;


// Tile Configuration
template<
    int BLOCK_M,
    int BLOCK_N,
    int BLOCK_K,
    int WARP_M,
    int WARP_N
>
struct TileConfig
{
    static constexpr int BM = BLOCK_M;
    static constexpr int BN = BLOCK_N;
    static constexpr int BK = BLOCK_K;

    static constexpr int WARP_TILE_M = WARP_M;
    static constexpr int WARP_TILE_N = WARP_N;

    static constexpr int WARP_NUM_M =
        BM / WARP_TILE_M;

    static constexpr int WARP_NUM_N =
        BN / WARP_TILE_N;

    static constexpr int WARPS =
        WARP_NUM_M * WARP_NUM_N;

    static constexpr int THREADS =
        WARPS * WARP_SIZE;

    static constexpr int FM =
        WARP_TILE_M / WM;

    static constexpr int FN =
        WARP_TILE_N / WN;

    static constexpr int B_PAIRS = FN / 2;

    static constexpr int K_TILES = BK / WK;

    static constexpr int X_SHARED_ROWS =
        BM * BK / SHARED_COLS;

    static constexpr int W_SHARED_ROWS =
        BN * BK / SHARED_COLS;

    static constexpr int SMEM_BYTES =
        2 * (BM * BK + BN * BK) * sizeof(__half);

    static_assert(BM % WARP_TILE_M == 0);
    static_assert(BN % WARP_TILE_N == 0);

    static_assert(WARP_TILE_M % WM == 0);
    static_assert(WARP_TILE_N % (2 * WN) == 0);

    static_assert(BK == 32 || BK == 64);
    static_assert(BK % WK == 0);

    static_assert(BM * BK % SHARED_COLS == 0);
    static_assert(BN * BK % SHARED_COLS == 0);

    static_assert(THREADS >= 32);
    static_assert(THREADS <= 512);

    static_assert(SMEM_BYTES <= 48 * 1024);
};


// Shared Memory Swizzle
template<typename Config>
__device__ __forceinline__
void swizzle(
    int row,
    int col,
    int& newRow,
    int& newCol
)
{
    constexpr int BK = Config::BK;

    int mergedCol;

    if constexpr (BK == 32)
    {
        newRow = row / 2;

        mergedCol =
            (row % 2) * BK + col;
    }
    else
    {
        newRow = row;
        mergedCol = col;
    }

    const int chunk =
        mergedCol / SWIZZLE_SIZE;

    const int offset =
        mergedCol % SWIZZLE_SIZE;

    const int mask = newRow % 8;

    const int newChunk = chunk ^ mask;

    newCol =
        newChunk * SWIZZLE_SIZE + offset;
}


// Shared Memory Address
__device__ __forceinline__
uint32_t sharedAddr(const void* ptr)
{
    return static_cast<uint32_t>(
        __cvta_generic_to_shared(ptr)
    );
}


// Shared Memory -> Registers
__device__ __forceinline__
void ldmatrixX4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    const void* ptr
)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0, %1, %2, %3}, [%4];\n"

        : "=r"(r0), "=r"(r1),
          "=r"(r2), "=r"(r3)

        : "r"(sharedAddr(ptr))
    );
}


// Tensor Core MMA
__device__ __forceinline__
void mma(
    float (&acc)[4],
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

        : "+f"(acc[0]), "+f"(acc[1]),
          "+f"(acc[2]), "+f"(acc[3])

        : "r"(a0), "r"(a1),
          "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}


// Global Memory -> Shared Memory
template<typename Config, int TILE_ROWS>
__device__ __forceinline__
void loadTile(
    const __half* __restrict__ src,
    __half (*dst)[SHARED_COLS],
    int rowBase,
    int64_t kBase,
    int rows,
    int K,
    int tid,
    bool vectorAligned
)
{
    constexpr int BK = Config::BK;

    constexpr int THREADS = Config::THREADS;

    constexpr int TOTAL_VECS =
        TILE_ROWS * BK / VEC;

    constexpr int LOADS =
        (TOTAL_VECS + THREADS - 1) / THREADS;

    #pragma unroll
    for (int i = 0; i < LOADS; ++i)
    {
        const int vecId =
            tid + i * THREADS;

        if (vecId >= TOTAL_VECS)
            continue;

        const int row =
            vecId / (BK / VEC);

        const int col =
            (vecId % (BK / VEC)) * VEC;

        const int globalRow =
            rowBase + row;

        const int64_t globalCol =
            kBase + col;

        int sharedRow;
        int sharedCol;

        swizzle<Config>(
            row, col,
            sharedRow, sharedCol
        );

        __half* dstPtr =
            &dst[sharedRow][sharedCol];

        if (vectorAligned &&
            globalRow < rows &&
            globalCol + VEC <= K)
        {
            const __half* srcPtr =
                src +
                static_cast<int64_t>(globalRow) * K +
                globalCol;

            __pipeline_memcpy_async(
                dstPtr,
                srcPtr,
                sizeof(float4)
            );
        }
        else
        {
            #pragma unroll
            for (int j = 0; j < VEC; ++j)
            {
                if (globalRow < rows &&
                    globalCol + j < K)
                {
                    dstPtr[j] =
                        src[
                            static_cast<int64_t>(
                                globalRow
                            ) * K +
                            globalCol + j
                        ];
                }
                else
                {
                    dstPtr[j] =
                        __float2half_rn(0.0f);
                }
            }
        }
    }
}


// Load W Registers
template<typename Config>
__device__ __forceinline__
void loadWRegisters(
    uint32_t (&reg)[Config::B_PAIRS][4],
    const __half (*sW)[SHARED_COLS],
    int warpCol,
    int laneId,
    int kOffset
)
{
    constexpr int B_PAIRS =
        Config::B_PAIRS;

    constexpr int WARP_TILE_N =
        Config::WARP_TILE_N;

    #pragma unroll
    for (int j = 0; j < B_PAIRS; ++j)
    {
        const int wSharedRow =
            warpCol * WARP_TILE_N +
            j * WN * 2;

        const int wRow =
            wSharedRow +
            laneId % 8 +
            (laneId / 16) * 8;

        const int wCol =
            kOffset +
            ((laneId / 8) % 2) * 8;

        int sharedRow;
        int sharedCol;

        swizzle<Config>(
            wRow, wCol,
            sharedRow, sharedCol
        );

        ldmatrixX4(
            reg[j][0],
            reg[j][1],
            reg[j][2],
            reg[j][3],
            &sW[sharedRow][sharedCol]
        );
    }
}


// FP32 -> FP16 Output
__device__ __forceinline__
void storePair(
    __half* __restrict__ Y,
    int row,
    int col,
    int M,
    int N,
    float value0,
    float value1
)
{
    if (row >= M || col >= N)
        return;

    const int64_t offset =
        static_cast<int64_t>(row) * N + col;

    if (col + 1 < N && N % 2 == 0)
    {
        *reinterpret_cast<__half2*>(
            &Y[offset]
        ) = __floats2half2_rn(
            value0, value1
        );
    }
    else
    {
        Y[offset] =
            __float2half_rn(value0);

        if (col + 1 < N)
        {
            Y[offset + 1] =
                __float2half_rn(value1);
        }
    }
}



// FP32 Partial Result Store
__device__ __forceinline__
void storePair(
    float* __restrict__ Y,
    int row,
    int col,
    int M,
    int N,
    float value0,
    float value1
)
{
    if (row >= M || col >= N)
        return;

    const int64_t offset =
        static_cast<int64_t>(row) * N + col;

    if (col + 1 < N && N % 2 == 0)
    {
        *reinterpret_cast<float2*>(
            &Y[offset]
        ) = make_float2(value0, value1);
    }
    else
    {
        Y[offset] = value0;

        if (col + 1 < N)
            Y[offset + 1] = value1;
    }
}


// GEMM Final Kernel
template<typename Config, bool SPLIT_K = false>
__launch_bounds__(Config::THREADS)
__global__ void gemmFinalKernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    std::conditional_t<SPLIT_K, float, __half>*
        __restrict__ Y,
    int M,
    int N,
    int K,
    bool xAligned,
    bool wAligned
)
{
    constexpr int BM = Config::BM;
    constexpr int BN = Config::BN;
    constexpr int BK = Config::BK;

    constexpr int WARP_TILE_M =
        Config::WARP_TILE_M;

    constexpr int WARP_TILE_N =
        Config::WARP_TILE_N;

    constexpr int WARP_NUM_N =
        Config::WARP_NUM_N;

    constexpr int FM = Config::FM;
    constexpr int FN = Config::FN;

    constexpr int B_PAIRS =
        Config::B_PAIRS;

    constexpr int K_TILES =
        Config::K_TILES;

    constexpr int X_SHARED_ROWS =
        Config::X_SHARED_ROWS;

    constexpr int W_SHARED_ROWS =
        Config::W_SHARED_ROWS;


    // Shared Memory Double Buffering
    __shared__ __align__(32)
    __half sX[2][X_SHARED_ROWS][SHARED_COLS];

    __shared__ __align__(32)
    __half sW[2][W_SHARED_ROWS][SHARED_COLS];

    const int tid = threadIdx.x;

    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;

    const int warpId = tid / WARP_SIZE;
    const int laneId = tid % WARP_SIZE;

    const int warpRow =
        warpId / WARP_NUM_N;

    const int warpCol =
        warpId % WARP_NUM_N;

    float acc[FM][FN][4] = {};

    const int totalPhases =
        (K - 1) / BK + 1;

    int phaseBegin = 0;
    int phaseEnd = totalPhases;

    if constexpr (SPLIT_K)
    {
        const int splitId = blockIdx.z;
        const int splitCount = gridDim.z;

        phaseBegin =
            static_cast<int64_t>(splitId) *
            totalPhases / splitCount;

        phaseEnd =
            static_cast<int64_t>(splitId + 1) *
            totalPhases / splitCount;

        Y += static_cast<int64_t>(splitId) *
             M * N;
    }

    const int PHASES =
        phaseEnd - phaseBegin;

    const int64_t firstKBase =
        static_cast<int64_t>(phaseBegin) * BK;


    // Prefetch Phase 0
    loadTile<Config, BM>(
        X,
        sX[0],
        blockRow,
        firstKBase,
        M,
        K,
        tid,
        xAligned
    );

    loadTile<Config, BN>(
        W,
        sW[0],
        blockCol,
        firstKBase,
        N,
        K,
        tid,
        wAligned
    );

    __pipeline_commit();


    // Main Loop
    for (int phase = 0;
         phase < PHASES;
         ++phase)
    {
        const int current = phase % 2;
        const int next = (phase + 1) % 2;

        __pipeline_wait_prior(0);
        __syncthreads();


        // Prefetch Next Phase
        if (phase + 1 < PHASES)
        {
            const int64_t nextKBase =
                (
                    static_cast<int64_t>(phaseBegin) +
                    phase + 1
                ) * BK;

            loadTile<Config, BM>(
                X,
                sX[next],
                blockRow,
                nextKBase,
                M,
                K,
                tid,
                xAligned
            );

            loadTile<Config, BN>(
                W,
                sW[next],
                blockCol,
                nextKBase,
                N,
                K,
                tid,
                wAligned
            );

            __pipeline_commit();
        }


        // W Register Double Buffering
        uint32_t wReg[2][B_PAIRS][4];

        loadWRegisters<Config>(
            wReg[0],
            sW[current],
            warpCol,
            laneId,
            0
        );


        // Compute Current Phase
        #pragma unroll
        for (int kTile = 0;
             kTile < K_TILES;
             ++kTile)
        {
            const int kOffset =
                kTile * WK;

            const int currentReg =
                kTile % 2;

            const int nextReg =
                (kTile + 1) % 2;

            uint32_t xReg[FM][4];


            // Load X Registers
            #pragma unroll
            for (int i = 0; i < FM; ++i)
            {
                const int xSharedRow =
                    warpRow * WARP_TILE_M +
                    i * WM;

                const int xRow =
                    xSharedRow +
                    laneId % 16;

                const int xCol =
                    kOffset +
                    (laneId / 16) * 8;

                int sharedRow;
                int sharedCol;

                swizzle<Config>(
                    xRow, xCol,
                    sharedRow, sharedCol
                );

                ldmatrixX4(
                    xReg[i][0],
                    xReg[i][1],
                    xReg[i][2],
                    xReg[i][3],
                    &sX[current]
                       [sharedRow]
                       [sharedCol]
                );
            }


            // Prefetch Next W Registers
            if (kTile + 1 < K_TILES)
            {
                loadWRegisters<Config>(
                    wReg[nextReg],
                    sW[current],
                    warpCol,
                    laneId,
                    (kTile + 1) * WK
                );
            }


            // Tensor Core MMA
            #pragma unroll
            for (int j = 0;
                 j < B_PAIRS;
                 ++j)
            {
                #pragma unroll
                for (int i = 0;
                     i < FM;
                     ++i)
                {
                    mma(
                        acc[i][2 * j],
                        xReg[i][0],
                        xReg[i][1],
                        xReg[i][2],
                        xReg[i][3],
                        wReg[currentReg][j][0],
                        wReg[currentReg][j][1]
                    );

                    mma(
                        acc[i][2 * j + 1],
                        xReg[i][0],
                        xReg[i][1],
                        xReg[i][2],
                        xReg[i][3],
                        wReg[currentReg][j][2],
                        wReg[currentReg][j][3]
                    );
                }
            }
        }
    }


    // Lane Mapping
    const int groupId = laneId / 4;
    const int threadId = laneId % 4;


    // Registers -> Global Memory
    #pragma unroll
    for (int i = 0; i < FM; ++i)
    {
        const int yRow =
            blockRow +
            warpRow * WARP_TILE_M +
            i * WM;

        #pragma unroll
        for (int j = 0; j < FN; ++j)
        {
            const int yCol =
                blockCol +
                warpCol * WARP_TILE_N +
                j * WN;

            const int row0 =
                yRow + groupId;

            const int row1 =
                yRow + groupId + 8;

            const int col =
                yCol + threadId * 2;

            storePair(
                Y,
                row0,
                col,
                M,
                N,
                acc[i][j][0],
                acc[i][j][1]
            );

            storePair(
                Y,
                row1,
                col,
                M,
                N,
                acc[i][j][2],
                acc[i][j][3]
            );
        }
    }
}

// Split-K Reduction Kernel
constexpr int REDUCE_BLOCK_SIZE = 256;

__global__ void splitKReduceKernel(
    const float* __restrict__ partial,
    __half* __restrict__ Y,
    int64_t elements,
    int splitCount
)
{
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) *
        blockDim.x + threadIdx.x;

    const int64_t stride =
        static_cast<int64_t>(gridDim.x) *
        blockDim.x;

    for (int64_t i = tid;
         i < elements;
         i += stride)
    {
        float sum = 0.0f;

        for (int split = 0;
             split < splitCount;
             ++split)
        {
            sum += partial[
                static_cast<int64_t>(split) *
                elements + i
            ];
        }

        Y[i] = __float2half_rn(sum);
    }
}

struct GemmDispatchEntry
{
    int64_t M;
    int64_t N;
    int64_t K;

    int configId;
    int splitK;
};

constexpr GemmDispatchEntry DISPATCH_TABLE[] = {
    {1, 128, 896, 27, 1},
    {16, 128, 896, 27, 8},
    {37, 128, 896, 27, 8},
    {64, 128, 896, 27, 8},
    {128, 128, 896, 30, 8},
    {256, 128, 896, 27, 1},
    {512, 128, 896, 27, 1},
    {1024, 128, 896, 30, 1},
    {1, 896, 896, 27, 1},
    {16, 896, 896, 27, 8},
    {37, 896, 896, 27, 4},
    {64, 896, 896, 30, 4},
    {128, 896, 896, 30, 4},
    {256, 896, 896, 30, 1},
    {512, 896, 896, 33, 1},
    {1024, 896, 896, 34, 1},
    {1, 896, 4864, 27, 1},
    {16, 896, 4864, 28, 16},
    {37, 896, 4864, 30, 8},
    {64, 896, 4864, 30, 8},
    {128, 896, 4864, 30, 4},
    {256, 896, 4864, 30, 1},
    {512, 896, 4864, 30, 1},
    {1024, 896, 4864, 35, 1},
    {1, 4864, 896, 27, 1},
    {16, 4864, 896, 27, 1},
    {37, 4864, 896, 28, 1},
    {64, 4864, 896, 30, 1},
    {128, 4864, 896, 33, 1},
    {256, 4864, 896, 33, 1},
    {512, 4864, 896, 33, 1},
    {1024, 4864, 896, 21, 1},
    {1, 151936, 896, 28, 1},
    {37, 151936, 896, 33, 1},
    {128, 151936, 896, 35, 1},
};


struct GemmDispatchConfig
{
    int configId;
    int splitK;
};


GemmDispatchConfig selectGemmConfig(
    int64_t M,
    int64_t N,
    int64_t K
)
{
    const GemmDispatchEntry* best = nullptr;

    int64_t bestDistance =
        std::numeric_limits<int64_t>::max();

    for (const auto& entry : DISPATCH_TABLE)
    {
        if (entry.N != N || entry.K != K)
            continue;

        // Exact shape
        if (entry.M == M)
        {
            return {
                entry.configId,
                entry.splitK
            };
        }

        // Nearest measured M
        const int64_t distance =
            M >= entry.M
            ? M - entry.M
            : entry.M - M;

        if (best == nullptr ||
            distance < bestDistance ||
            (distance == bestDistance &&
             entry.M < best->M))
        {
            best = &entry;
            bestDistance = distance;
        }
    }

    if (best != nullptr)
    {
        return {
            best->configId,
            best->splitK
        };
    }

    // Untuned shape fallback
    if (M <= 16)
        return {27, 1};

    if (M <= 64)
        return {30, 1};

    if (M <= 256)
        return {33, 1};

    return {0, 1};
}

// 根据原有配置编号选择模板实例
template<typename F>
decltype(auto) dispatchConfig(
    int configId,
    F&& fn
)
{
    switch (configId)
    {
        case 0:
            return fn(TileConfig<128, 128, 32, 64, 32>{});
        case 21:
            return fn(TileConfig<64, 128, 32, 64, 32>{});
        case 27:
            return fn(TileConfig<16, 32, 64, 16, 16>{});
        case 28:
            return fn(TileConfig<16, 64, 64, 16, 32>{});
        case 30:
            return fn(TileConfig<32, 64, 64, 16, 32>{});
        case 33:
            return fn(TileConfig<64, 64, 64, 32, 32>{});
        case 34:
            return fn(TileConfig<64, 128, 64, 64, 32>{});
        case 35:
            return fn(TileConfig<128, 64, 64, 64, 32>{});

        default:
            throw std::invalid_argument(
                "Invalid GEMM configuration"
            );
    }
}

// GEMM 实际执行计划
struct GemmPlan
{
    int configId;
    int splitCount;
    std::size_t workspaceBytes;
};

// 生成实际执行计划
GemmPlan makePlan(
    int64_t M,
    int64_t N,
    int64_t K
)
{
    detail::require(
        M >= 0 && N >= 0 && K >= 0,
        "Matrix dimensions must be non-negative"
    );

    const auto selected =
        selectGemmConfig(M, N, K);

    return dispatchConfig(
        selected.configId,
        [&](auto config)
        {
            using Config = decltype(config);

            // 空矩阵不需要工作空间
            if (M == 0 || N == 0 || K == 0)
            {
                return GemmPlan{
                    selected.configId, 1, 0
                };
            }

            detail::require(
                M <= 65535LL * Config::BM &&
                N <= std::numeric_limits<int>::max() &&
                K <= std::numeric_limits<int>::max(),
                "Matrix dimensions exceed kernel limits"
            );

            // 防止 Split-K 产生空分区
            const int totalPhases =
                static_cast<int>(
                    (K - 1) / Config::BK + 1
                );

            const int splits =
                std::min(
                    selected.splitK,
                    totalPhases
                );

            std::size_t bytes = 0;

            if (splits > 1)
            {
                const uint64_t elements =
                    static_cast<uint64_t>(M) *
                    static_cast<uint64_t>(N);

                detail::require(
                    elements <=
                    std::numeric_limits<std::size_t>::max()
                    / sizeof(float) / splits,
                    "GEMM workspace size overflow"
                );

                bytes =
                    static_cast<std::size_t>(elements) *
                    splits * sizeof(float);
            }

            return GemmPlan{
                selected.configId,
                splits,
                bytes
            };
        }
    );
}

// 启动原有 GEMM Kernel
template<typename Config>
void launchNativeGemm(
    const Tensor& X,
    const Tensor& W,
    Tensor& Y,
    Buffer& workspace,
    int splitCount,
    cudaStream_t stream
)
{
    const int64_t M = X.shape()[0];
    const int64_t N = W.shape()[0];
    const int64_t K = X.shape()[1];

    const auto* XPtr =
        detail::dataPtr<__half>(X);

    const auto* WPtr =
        detail::dataPtr<__half>(W);

    auto* YPtr =
        detail::dataPtr<__half>(Y);

    const bool xAligned =
        K % VEC == 0 &&
        reinterpret_cast<std::uintptr_t>(
            XPtr
        ) % 16 == 0;

    const bool wAligned =
        K % VEC == 0 &&
        reinterpret_cast<std::uintptr_t>(
            WPtr
        ) % 16 == 0;

    const dim3 block(Config::THREADS);

    // 普通 GEMM：直接写入最终结果
    if (splitCount == 1)
    {
        const dim3 grid(
            (N + Config::BN - 1) / Config::BN,
            (M + Config::BM - 1) / Config::BM
        );

        gemmFinalKernel<Config>
            <<<grid, block, 0, stream>>>(
                XPtr,
                WPtr,
                YPtr,
                static_cast<int>(M),
                static_cast<int>(N),
                static_cast<int>(K),
                xAligned,
                wAligned
            );

        CUDA_CHECK(cudaGetLastError());

        return;
    }

    // Split-K：使用调用者提前申请的 Workspace
    float* partialPtr =
        static_cast<float*>(workspace.data());

    const dim3 grid(
        (N + Config::BN - 1) / Config::BN,
        (M + Config::BM - 1) / Config::BM,
        splitCount
    );

    // 第一阶段：并行计算各个 K 分区
    gemmFinalKernel<Config, true>
        <<<grid, block, 0, stream>>>(
            XPtr,
            WPtr,
            partialPtr,
            static_cast<int>(M),
            static_cast<int>(N),
            static_cast<int>(K),
            xAligned,
            wAligned
        );

    CUDA_CHECK(cudaGetLastError());

    // 第二阶段：规约所有 Partial
    const int64_t elements = M * N;

    const int64_t requiredBlocks =
        (elements - 1) / REDUCE_BLOCK_SIZE + 1;

    const int reduceBlocks =
        static_cast<int>(
            std::min<int64_t>(
                requiredBlocks, 65535
            )
        );

    splitKReduceKernel
        <<<reduceBlocks,
           REDUCE_BLOCK_SIZE,
           0,
           stream>>>(
                partialPtr,
                YPtr,
                elements,
                splitCount
           );

    CUDA_CHECK(cudaGetLastError());
}

} // namespace

// 查询指定矩阵形状需要多少临时显存
std::size_t gemmWorkspaceBytes(
    int64_t M,
    int64_t N,
    int64_t K
)
{
    return makePlan(M, N, K).workspaceBytes;
}

// 原生 GEMM 接口
void gemm(
    const Tensor& X,
    const Tensor& W,
    Tensor& Y,
    Buffer& workspace,
    const CudaContext& context
)
{
    // 检查设备、类型和连续布局
    detail::checkTensor(X, context);
    detail::checkTensor(W, context);
    detail::checkTensor(Y, context);

    detail::require(
        X.dtype() == DType::FP16 &&
        W.dtype() == DType::FP16 &&
        Y.dtype() == DType::FP16,
        "GEMM requires FP16 tensors"
    );

    detail::require(
        X.ndim() == 2 &&
        W.ndim() == 2 &&
        Y.ndim() == 2,
        "Expected X[M,K], W[N,K], Y[M,N]"
    );

    const int64_t M = X.shape()[0];
    const int64_t N = W.shape()[0];
    const int64_t K = X.shape()[1];

    detail::require(
        W.shape()[1] == K &&
        Y.shape()[0] == M &&
        Y.shape()[1] == N,
        "GEMM shape mismatch"
    );

    detail::require(
        &Y != &X && &Y != &W,
        "GEMM output alias is not supported"
    );

    const GemmPlan plan =
        makePlan(M, N, K);

    // 检查 Workspace 容量及设备
    if (plan.workspaceBytes > 0)
    {
        detail::require(
            workspace.device() == context.device(),
            "GEMM workspace device mismatch"
        );

        detail::require(
            workspace.data() != nullptr &&
            workspace.bytes() >= plan.workspaceBytes,
            "Insufficient GEMM workspace"
        );
    }

    if (M == 0 || N == 0)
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

    dispatchConfig(
        plan.configId,
        [&](auto config)
        {
            using Config = decltype(config);

            launchNativeGemm<Config>(
                X,
                W,
                Y,
                workspace,
                plan.splitCount,
                stream
            );
        }
    );
}

} // namespace minillm::ops
