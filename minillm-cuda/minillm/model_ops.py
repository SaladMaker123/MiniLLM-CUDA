import torch

from minillm.extension import (
    rmsnorm,
    swiglu,
    rope_final,
    gemm_final,
    gemv_final,
    prefill_attention_final,
    decode_attention_final,
)


# ============================================================
# Linear Projection
#
# 输入:
# X: [B, S, K]
# W: [N, K]
# Bias: [N]
#
# 输出:
# Y: [B, S, N]
# ============================================================

def linear(X, W, bias=None):

    B, S, K = X.shape

    N = W.shape[0]

    M = B * S

    X = X.reshape(M, K).contiguous()

    # 单 Token 使用 GEMV
    if M == 1:

        Y = gemv_final(
            W,
            X.reshape(K),
        )

    # 多 Token 使用 GEMM
    else:

        Y = gemm_final(
            X,
            W,
        )

    Y = Y.reshape(B, S, N)

    # Q、K、V 投影包含 Bias
    if bias is not None:

        Y = Y + bias

    return Y


# ============================================================
# RMSNorm
#
# X: [B, S, Hidden]
# W: [Hidden]
# ============================================================

def rms_norm(X, W, eps):

    return rmsnorm(
        X.contiguous(),
        W,
        eps,
    )


# ============================================================
# SwiGLU
#
# G、U: [B, S, Intermediate]
# ============================================================

def swi_glu(G, U):

    return swiglu(
        G.contiguous(),
        U.contiguous(),
    )


# ============================================================
# 创建 RoPE 位置编码表
#
# Cos、Sin:
# [max_seq_len, head_dim / 2]
# ============================================================

def build_rope_cache(
    max_seq_len,
    head_dim,
    rope_theta,
    device="cuda",
    dtype=torch.float16,
):

    # 使用 FP32 计算旋转频率

    indices = torch.arange(
        0,
        head_dim,
        2,
        dtype=torch.float32,
        device=device,
    )

    inv_freq = 1.0 / (
        rope_theta ** (
            indices / head_dim
        )
    )

    positions = torch.arange(
        max_seq_len,
        dtype=torch.float32,
        device=device,
    )

    freqs = torch.outer(
        positions,
        inv_freq,
    )

    Cos = freqs.cos().to(dtype)

    Sin = freqs.sin().to(dtype)

    return Cos.contiguous(), Sin.contiguous()


# ============================================================
# RoPE
#
# 输入:
# Q: [B, S, H_Q, D]
# K: [B, S, H_KV, D]
# Cos、Sin: [S, D/2]
#
# 输出:
# Q: [B, H_Q, S, D]
# K: [B, H_KV, S, D]
# ============================================================

def apply_rope(Q, K, Cos, Sin):

    B, S, H_Q, D = Q.shape

    H_KV = K.shape[2]

    # 转换为自研 RoPE 要求的 THD 布局

    Q = Q.reshape(
        B * S, H_Q, D
    ).contiguous()

    K = K.reshape(
        B * S, H_KV, D
    ).contiguous()

    Cos = Cos.unsqueeze(0).expand(
        B, S, D // 2
    ).reshape(
        B * S, D // 2
    ).contiguous()

    Sin = Sin.unsqueeze(0).expand(
        B, S, D // 2
    ).reshape(
        B * S, D // 2
    ).contiguous()

    Q, K = rope_final(
        Q,
        K,
        Cos,
        Sin,
    )

    # 转换为 Attention 要求的 BHSD 布局

    Q = Q.reshape(
        B, S, H_Q, D
    ).transpose(1, 2).contiguous()

    K = K.reshape(
        B, S, H_KV, D
    ).transpose(1, 2).contiguous()

    return Q, K


# ============================================================
# Attention
#
# Prefill:
# Q、K、V 使用完整序列
#
# Decode:
# Q 只包含当前 Token
# K、V 包含全部有效 KV Cache
# ============================================================

def attention(Q, K, V, *, is_prefill):

    Q = Q.contiguous()

    K = K.contiguous()

    V = V.contiguous()

    if is_prefill:

        return prefill_attention_final(
            Q,
            K,
            V,
            causal=True,
        )

    return decode_attention_final(
        Q,
        K,
        V,
    )


# ============================================================
# Attention 输出形状恢复
#
# [B, H_Q, S, D]
#       ↓
# [B, S, Hidden]
# ============================================================

def merge_heads(O):

    B, H, S, D = O.shape

    return O.transpose(
        1, 2
    ).contiguous().reshape(
        B, S, H * D
    )
