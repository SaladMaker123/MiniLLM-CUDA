#pragma once

#include "minillm/model_config.h"
#include "minillm/tensor.h"
#include "minillm/cuda_context.h"

#include <cstdint>

namespace minillm {

class RopeTable {
public:
    // 初始化完整的 COS 和 SIN 参数表
    RopeTable(
        const ModelConfig& config,
        int64_t maxSeqLen,
        Device device = Device::cuda());

    RopeTable(const RopeTable&) = delete;
    RopeTable& operator=(const RopeTable&) = delete;

    // 获取整个参数表
    const Tensor& cosTable() const noexcept;
    const Tensor& sinTable() const noexcept;

    int64_t capacity() const noexcept;
    int64_t headDim() const noexcept;

    // 提取指定位置的参数
    //
    // 输出 Cos、Sin: [B*S, D/2]
    void gather(
        int64_t startPos,
        int64_t B,
        int64_t S,
        Tensor& cos,
        Tensor& sin,
        const CudaContext& context) const;

private:
    int64_t maxSeqLen_;
    int64_t headDim_;

    Tensor cosTable_;
    Tensor sinTable_;
};

}  // namespace minillm
