#pragma once

#include "minillm/operators.h"

#include <stdexcept>

namespace minillm::ops::detail {

// 参数合法性检查
inline void require(
    bool condition,
    const char* message
) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

// 检查 Tensor 是否可用于当前 CUDA Context
inline void checkTensor(
    const Tensor& tensor,
    const CudaContext& context
) {
    require(
        !tensor.shape().empty(),
        "Uninitialized Tensor"
    );

    require(
        tensor.device().isCUDA(),
        "Tensor must be on CUDA device"
    );

    require(
        tensor.device() == context.device(),
        "Tensor device does not match context"
    );

    require(
        tensor.dtype() == DType::FP16 ||
        tensor.dtype() == DType::FP32,
        "Tensor must be FP16 or FP32"
    );

    require(
        tensor.isContiguous(),
        "Tensor must be contiguous"
    );
}

// 获取只读类型化指针
template<typename T>
inline const T* dataPtr(const Tensor& tensor) {
    return static_cast<const T*>(tensor.data());
}

// 获取可写类型化指针
template<typename T>
inline T* dataPtr(Tensor& tensor) {
    return static_cast<T*>(tensor.data());
}

}  // namespace minillm::ops::detail
