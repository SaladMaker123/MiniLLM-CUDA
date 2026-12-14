import torch
import torch.nn.functional as F

from minillm.model_weights import load_model_weights

from minillm.model_ops import (
    linear,
    rms_norm,
    swi_glu,
    build_rope_cache,
    apply_rope,
    attention,
    merge_heads,
)


DEVICE = "cuda"
DTYPE = torch.float16

ATOL = 2e-3
RTOL = 5e-3


def randn(*shape):

    return torch.randn(
        *shape,
        device=DEVICE,
        dtype=DTYPE,
    )


def check(name, actual, expected):

    torch.testing.assert_close(
        actual,
        expected,
        atol=ATOL,
        rtol=RTOL,
        msg=lambda msg: f"{name}\n{msg}",
    )

    assert actual.shape == expected.shape

    assert actual.dtype == expected.dtype

    print(f"PASS: {name}", flush=True)


# ============================================================
# Linear Projection
# ============================================================

def test_linear(weights):

    layer = weights.layers[0]

    projections = [
        ("Q", layer.q_weight, layer.q_bias),
        ("K", layer.k_weight, layer.k_bias),
        ("V", layer.v_weight, layer.v_bias),
        ("O", layer.o_weight, None),
        ("Gate", layer.gate_weight, None),
        ("Up", layer.up_weight, None),
        ("Down", layer.down_weight, None),
        ("LM Head", weights.lm_head, None),
    ]

    for B, S in [
        (1, 1),
        (1, 37),
        (2, 1),
        (2, 5),
        (4, 1),
    ]:

        for name, W, bias in projections:

            X = randn(
                B, S, W.shape[1]
            ) * 0.1

            actual = linear(
                X,
                W,
                bias,
            )

            expected = F.linear(
                X,
                W,
            )

            if bias is not None:

                expected = expected + bias

            check(
                f"Linear {name} B={B} S={S}",
                actual,
                expected,
            )


# ============================================================
# RMSNorm
# ============================================================

def test_rmsnorm(weights):

    W = weights.layers[0].input_layernorm

    eps = weights.config.rms_norm_eps

    for B, S in [
        (1, 1),
        (1, 128),
        (4, 1),
    ]:

        X = randn(B, S, 896)

        actual = rms_norm(
            X, W, eps
        )

        X32 = X.float()

        expected = (
            X32
            * torch.rsqrt(
                X32.square().mean(
                    dim=-1,
                    keepdim=True,
                ) + eps
            )
            * W.float()
        ).half()

        check(
            f"RMSNorm B={B} S={S}",
            actual,
            expected,
        )


# ============================================================
# SwiGLU
# ============================================================

def test_swiglu():

    for B, S in [
        (1, 1),
        (1, 128),
        (4, 1),
    ]:

        G = randn(B, S, 4864)

        U = randn(B, S, 4864)

        actual = swi_glu(G, U)

        expected = (
            F.silu(G.float())
            * U.float()
        ).half()

        check(
            f"SwiGLU B={B} S={S}",
            actual,
            expected,
        )


# ============================================================
# RoPE
# ============================================================

def reference_rope(X, Cos, Sin):

    X1, X2 = X.chunk(
        2, dim=-1
    )

    Cos = Cos[None, :, None, :]

    Sin = Sin[None, :, None, :]

    Y1 = X1 * Cos - X2 * Sin

    Y2 = X2 * Cos + X1 * Sin

    Y = torch.cat(
        [Y1, Y2],
        dim=-1,
    )

    return Y.transpose(
        1, 2
    ).contiguous()


def test_rope(weights):

    Cos, Sin = build_rope_cache(
        max_seq_len=8192,
        head_dim=64,
        rope_theta=weights.config.rope_theta,
    )

    assert Cos.shape == (8192, 32)

    assert Sin.shape == (8192, 32)

    for B, S, start in [
        (1, 1, 0),
        (1, 128, 0),
        (1, 1, 4096),
        (2, 16, 0),
        (4, 1, 1024),
    ]:

        Q = randn(B, S, 14, 64)

        K = randn(B, S, 2, 64)

        c = Cos[start:start + S]

        s = Sin[start:start + S]

        actual_q, actual_k = apply_rope(
            Q, K, c, s
        )

        expected_q = reference_rope(
            Q, c, s
        )

        expected_k = reference_rope(
            K, c, s
        )

        check(
            f"RoPE Q B={B} S={S} pos={start}",
            actual_q,
            expected_q,
        )

        check(
            f"RoPE K B={B} S={S} pos={start}",
            actual_k,
            expected_k,
        )


# ============================================================
# Attention
# ============================================================

def reference_attention(Q, K, V, causal):

    group_size = (
        Q.shape[1] // K.shape[1]
    )

    K = K.float().repeat_interleave(
        group_size,
        dim=1,
    )

    V = V.float().repeat_interleave(
        group_size,
        dim=1,
    )

    scores = torch.matmul(
        Q.float(),
        K.transpose(-1, -2),
    ) / 8.0

    if causal:

        S = Q.shape[2]

        mask = torch.ones(
            S, S,
            device=DEVICE,
            dtype=torch.bool,
        ).triu(1)

        scores = scores.masked_fill(
            mask,
            float("-inf"),
        )

    P = torch.softmax(
        scores,
        dim=-1,
    )

    return torch.matmul(
        P, V
    ).half()


def test_attention():

    for B, S in [
        (1, 16),
        (1, 128),
        (2, 128),
        (4, 128),
    ]:

        Q = randn(B, 14, S, 64)

        K = randn(B, 2, S, 64)

        V = randn(B, 2, S, 64)

        actual = attention(
            Q, K, V,
            is_prefill=True,
        )

        expected = reference_attention(
            Q, K, V,
            causal=True,
        )

        check(
            f"Prefill Attention B={B} S={S}",
            actual,
            expected,
        )

    for B, S in [
        (1, 1),
        (1, 37),
        (1, 4097),
        (2, 128),
        (4, 4096),
    ]:

        Q = randn(B, 14, 1, 64)

        K = randn(B, 2, S, 64)

        V = randn(B, 2, S, 64)

        actual = attention(
            Q, K, V,
            is_prefill=False,
        )

        expected = reference_attention(
            Q, K, V,
            causal=False,
        )

        check(
            f"Decode Attention B={B} S={S}",
            actual,
            expected,
        )


# ============================================================
# Merge Heads
# ============================================================

def test_merge_heads():

    for B, S in [
        (1, 1),
        (1, 128),
        (4, 16),
    ]:

        O = randn(
            B, 14, S, 64
        )

        actual = merge_heads(O)

        expected = O.permute(
            0, 2, 1, 3
        ).reshape(
            B, S, 896
        )

        check(
            f"Merge Heads B={B} S={S}",
            actual,
            expected,
        )


# ============================================================
# Main
# ============================================================

@torch.inference_mode()
def main():

    torch.manual_seed(2026)

    torch.backends.cuda.matmul.allow_tf32 = False

    weights, tokenizer = load_model_weights()

    print("\n========== LINEAR ==========")

    test_linear(weights)

    print("\n========== RMSNORM ==========")

    test_rmsnorm(weights)

    print("\n========== SWIGLU ==========")

    test_swiglu()

    print("\n========== ROPE ==========")

    test_rope(weights)

    print("\n========== ATTENTION ==========")

    test_attention()

    print("\n========== MERGE HEADS ==========")

    test_merge_heads()

    torch.cuda.synchronize()

    print("\n===================================")
    print("MODEL OPS ALL CHECKS PASSED")
    print("===================================")


if __name__ == "__main__":

    main()
