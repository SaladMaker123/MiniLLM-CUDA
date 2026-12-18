#pragma once

#include "minillm/tensor.h"
#include "minillm/cuda_context.h"

namespace minillm::ops {

// RMSNorm
void rmsNorm(
    const Tensor& X,
    const Tensor& W,
    Tensor& Y,
    float eps,
    const CudaContext& context
);

// SwiGLU
void swiGLU(
    const Tensor& G,
    const Tensor& U,
    Tensor& Y,
    const CudaContext& context
);


// RoPE：THD 连续布局
void rope(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& Cos,
    const Tensor& Sin,
    Tensor& QOut,
    Tensor& KOut,
    const CudaContext& context
);

// Softmax：FP16 二维矩阵
void softmax(
    const Tensor& X,
    Tensor& Y,
    const CudaContext& context
);

}  // namespace minillm::ops
