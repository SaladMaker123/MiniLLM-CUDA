import torch

from .model_ops import (
    linear,
    rms_norm,
    swi_glu,
    apply_rope,
    attention,
    merge_heads,
)


@torch.inference_mode()
def decoder_layer(
    hidden_states,
    layer_weights,
    config,
    kv_cache,
    layer_idx,
    rope_cos,
    rope_sin,
    *,
    is_prefill,
):
    B, S, H = hidden_states.shape

    if H != config.hidden_size or S == 0:
        raise ValueError("Invalid hidden states shape")

    start_pos = kv_cache.layer_length(layer_idx)
    end_pos = start_pos + S

    if is_prefill and start_pos != 0:
        raise ValueError("Prefill requires empty cache")

    if not is_prefill and (S != 1 or start_pos == 0):
        raise ValueError("Invalid decode input")

    if end_pos > min(rope_cos.shape[0], rope_sin.shape[0]):
        raise ValueError("RoPE cache capacity exceeded")

    cos = rope_cos[start_pos:end_pos].contiguous()
    sin = rope_sin[start_pos:end_pos].contiguous()

    hidden_states = hidden_states.contiguous()

    # 1. 保存残差
    residual = hidden_states

    # 2. Input RMSNorm
    X = rms_norm(
        hidden_states,
        layer_weights.input_layernorm,
        config.rms_norm_eps,
    )

    # 3. QKV 线性投影
    Q = linear(X, layer_weights.q_weight, layer_weights.q_bias)
    K = linear(X, layer_weights.k_weight, layer_weights.k_bias)
    V = linear(X, layer_weights.v_weight, layer_weights.v_bias)

    # 4. 转换为 BSHD 布局
    Q = Q.reshape(
        B, S, config.num_attention_heads, config.head_dim
    )

    K = K.reshape(
        B, S, config.num_key_value_heads, config.head_dim
    )

    V = V.reshape(
        B, S, config.num_key_value_heads, config.head_dim
    )

    # 5. RoPE：输出为连续 BHSD 布局
    Q, K = apply_rope(Q, K, cos, sin)

    # 6. V 转换为连续 BHSD 布局
    V = V.transpose(1, 2).contiguous()

    # 7. 更新当前层 KV Cache
    K, V = kv_cache.update(layer_idx, K, V)

    # 8. Prefill / Decode Attention
    O = attention(Q, K, V, is_prefill=is_prefill)

    # 9. 合并 Attention Heads
    O = merge_heads(O)

    # 10. Output Projection
    O = linear(O, layer_weights.o_weight)

    # 11. 第一次残差连接
    hidden_states = residual + O

    # 12. 保存第二次残差
    residual = hidden_states

    # 13. Post Attention RMSNorm
    X = rms_norm(
        hidden_states,
        layer_weights.post_attention_layernorm,
        config.rms_norm_eps,
    )

    # 14. Gate / Up Projection
    G = linear(X, layer_weights.gate_weight)
    U = linear(X, layer_weights.up_weight)

    # 15. SwiGLU
    X = swi_glu(G, U)

    # 16. Down Projection
    # Batch=4 Decode 的小 M 场景采用多次 GEMV
    if (
        not is_prefill
        and X.shape == (4, 1, 4864)
        and layer_weights.down_weight.shape == (896, 4864)
    ):
        X = torch.cat(
            [
                linear(
                    X[b:b + 1].contiguous(),
                    layer_weights.down_weight,
                )
                for b in range(4)
            ],
            dim=0,
        )
    else:
        X = linear(X, layer_weights.down_weight)

    # 17. 第二次残差连接
    hidden_states = residual + X

    return hidden_states
