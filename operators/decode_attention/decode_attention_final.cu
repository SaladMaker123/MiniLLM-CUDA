#include <ATen/ATen.h>

#include <cstdint>

// ============================================================
// 已有算子接口声明
// ============================================================

at::Tensor decodeAttentionV2(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V
);

at::Tensor decodeAttentionV3(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V
);

at::Tensor decodeAttentionV6(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V
);

at::Tensor decodeAttentionTune(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    int64_t splitKV,
    int64_t reduceBlockSize,
    bool tileAligned
);

namespace
{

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

} // namespace

// ============================================================
// Decode Attention Final
//
// 根据输入形状自动选择已有的最优实现
// ============================================================

at::Tensor decodeAttentionFinal(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V
)
{
    // --------------------------------------------------------
    // 第1步：维度检查
    // 非法输入交给V3 Host接口统一检查
    // --------------------------------------------------------

    if (Q.dim() != 4 ||
        K.dim() != 4 ||
        V.dim() != 4)
    {
        return decodeAttentionV3(Q, K, V);
    }

    const int64_t B = Q.size(0);
    const int64_t H_Q = Q.size(1);
    const int64_t H_KV = K.size(1);
    const int64_t S = K.size(2);
    const int64_t D = Q.size(3);

    // --------------------------------------------------------
    // 第2步：非目标形状使用通用实现
    // --------------------------------------------------------

    if (H_Q != TARGET_H_Q ||
        H_KV != TARGET_H_KV ||
        D != TARGET_HEAD_DIM ||
        S <= 0 ||
        (B != 1 && B != 2 && B != 4))
    {
        return decodeAttentionV3(Q, K, V);
    }

    // --------------------------------------------------------
    // 第3步：Batch = 1
    // --------------------------------------------------------

    if (B == 1)
    {
        // 极短序列：单Kernel CUDA Core
        if (S <= 32)
        {
            return decodeAttentionV2(Q, K, V);
        }

        // 短序列：Split-KV CUDA Core
        if (S <= 256)
        {
            return decodeAttentionV3(Q, K, V);
        }

        // 保留V6在部分中长序列下的性能优势
        if (S >= 2048 && S <= 4096)
        {
            return decodeAttentionV6(Q, K, V);
        }
    }

    // --------------------------------------------------------
    // 第4步：Batch = 2
    // --------------------------------------------------------

    else if (B == 2)
    {
        if (S <= 48)
        {
            return decodeAttentionV2(Q, K, V);
        }

        if (S <= 256)
        {
            return decodeAttentionV3(Q, K, V);
        }

        if (S >= 3072 && S <= 4096)
        {
            return decodeAttentionV6(Q, K, V);
        }
    }

    // --------------------------------------------------------
    // 第5步：Batch = 4
    // --------------------------------------------------------

    else if (B == 4)
    {
        if (S <= 48)
        {
            return decodeAttentionV2(Q, K, V);
        }
    }

    // --------------------------------------------------------
    // 第6步：Tensor Core Tune
    // --------------------------------------------------------

    const TuneConfig config =
        selectTuneConfig(B, S);

    return decodeAttentionTune(
        Q,
        K,
        V,
        config.splitKV,
        REDUCE_BLOCK_SIZE,
        config.tileAligned
    );
}