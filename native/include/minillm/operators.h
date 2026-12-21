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


// GEMV：Y[N] = W[N,K] * X[K]
void gemv(
    const Tensor& W,
    const Tensor& X,
    Tensor& Y,
    const CudaContext& context
);


// 查询 GEMM 所需临时显存字节数
std::size_t gemmWorkspaceBytes(
    int64_t M,
    int64_t N,
    int64_t K
);

// GEMM：Y[M,N] = X[M,K] * W[N,K]^T
void gemm(
    const Tensor& X,
    const Tensor& W,
    Tensor& Y,
    Buffer& workspace,
    const CudaContext& context
);


// Prefill Attention：BHSD 连续布局
void prefillAttention(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    Tensor& O,
    bool causal,
    const CudaContext& context
);


// 查询 Decode Attention 工作空间大小
std::size_t decodeAttentionWorkspaceBytes(
    int64_t B,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S
);

// Decode Attention：BHSD 连续布局
void decodeAttention(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    Tensor& O,
    Buffer& workspace,
    const CudaContext& context
);

// 固定容量 KV Cache：
// K、V 的 Shape 为 [B,H_KV,Capacity,D]
// validSeqLen 为实际参与计算的序列长度
void decodeAttentionCached(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    Tensor& O,
    int64_t validSeqLen,
    Buffer& workspace,
    const CudaContext& context
);


}  // namespace minillm::ops


namespace minillm::ops {

// TASK018: Basic operators

void embedding(
    const Tensor& ids,
    const Tensor& weights,
    Tensor& output,
    const CudaContext& context
);

// 支持原地计算
void residualAdd(
    const Tensor& x,
    const Tensor& residual,
    Tensor& output,
    const CudaContext& context
);

// 支持原地计算
void biasAdd(
    const Tensor& x,
    const Tensor& bias,
    Tensor& output,
    const CudaContext& context
);

}  // namespace minillm::ops


namespace minillm::ops {

// TASK018: Layout conversion

void bshdToBhsd(
    const Tensor& input,
    Tensor& output,
    const CudaContext& context
);

void bhsdToBshd(
    const Tensor& input,
    Tensor& output,
    const CudaContext& context
);

}  // namespace minillm::ops


namespace minillm::ops {

// TASK018: Generation operators

// [B,S,H] -> [B,1,H]
void lastToken(
    const Tensor& input,
    Tensor& output,
    const CudaContext& context
);

// 查询 Argmax 临时显存需求
std::size_t argmaxWorkspaceBytes(
    int64_t B,
    int64_t vocabSize
);

// [B,V] 或 [B,1,V] -> [B,1] INT64
void argmax(
    const Tensor& logits,
    Tensor& ids,
    Buffer& workspace,
    const CudaContext& context
);

}  // namespace minillm::ops


namespace minillm::ops {

// TASK019: Linear

std::size_t linearWorkspaceBytes(
    int64_t M,
    int64_t N,
    int64_t K
);

void linear(
    Tensor& X,
    const Tensor& W,
    const Tensor* bias,
    Tensor& Y,
    Buffer& workspace,
    const CudaContext& context
);

} // namespace minillm::ops
