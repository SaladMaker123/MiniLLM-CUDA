#pragma once

#include "minillm/model.h"

#include <vector>

namespace minillm {

struct GenerationOptions {
    int64_t maxNewTokens = 128;

    // 空列表表示关闭 EOS 提前停止
    std::vector<int64_t> eosTokenIds;

    // -1 表示自动选择 EOS 或 0 作为 Padding
    int64_t padTokenId = -1;
};

// 可选的端到端性能计时
struct GenerationTiming {
    double ttftMs = 0.0;
    double totalMs = 0.0;
};

class GreedyGenerator {
public:
    GreedyGenerator(
        const NativeModel& model,
        int64_t batchSize,
        int64_t promptLength,
        GenerationOptions options);

    GreedyGenerator(const GreedyGenerator&) = delete;

    GreedyGenerator& operator=(
        const GreedyGenerator&) = delete;

    // 输入：CPU INT64 [B,S]
    // 输出：CPU INT64 [B,实际生成长度]
    // 不包含原始 Prompt
    Tensor generate(
        const Tensor& inputIds,
        GenerationTiming* timing = nullptr);

    int64_t seqLen() const noexcept;

    std::size_t allocatedBytes() const noexcept;

private:
    const NativeModel& model_;

    int64_t batchSize_;
    int64_t promptLength_;

    GenerationOptions options_;

    InferenceSession session_;

    // 生成循环使用的 GPU Tensor
    Tensor promptIds_;
    Tensor nextIds_;
    Tensor generated_;

    // EOS 结束状态
    Tensor eosIds_;
    Tensor finished_;
    Tensor anyUnfinished_;

    Buffer argmaxScratch_;
};

} // namespace minillm
