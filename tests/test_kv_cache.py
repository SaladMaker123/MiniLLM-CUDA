import torch

from minillm.kv_cache import KVCache
from minillm.model_ops import attention


def make_cache(B=1, layers=24, capacity=8192):

    return KVCache(
        num_layers=layers,
        batch_size=B,
        num_kv_heads=2,
        head_dim=64,
        max_seq_len=capacity,
    )


def randn(*shape):

    return torch.randn(
        *shape,
        device="cuda",
        dtype=torch.float16,
    )


def check_equal(actual, expected):

    torch.testing.assert_close(
        actual,
        expected,
        atol=0,
        rtol=0,
    )

    assert actual.is_contiguous()


def expect_error(fn, error_type):

    try:

        fn()

    except error_type:

        return

    raise AssertionError(
        f"Expected {error_type.__name__}"
    )


# ============================================================
# 24层缓存写入与追加
# ============================================================

def test_full_cache():

    for B in [1, 2, 4]:

        cache = make_cache(B)

        assert cache.seq_len == 0

        expected = []

        # Prefill 写入37个 Token
        for layer_idx in range(24):

            K = randn(B, 2, 37, 64)
            V = randn(B, 2, 37, 64)

            K_cache, V_cache = cache.update(
                layer_idx, K, V
            )

            check_equal(K_cache, K)
            check_equal(V_cache, V)

            expected.append(
                (K.clone(), V.clone())
            )

        assert cache.seq_len == 37

        # 连续执行5次 Decode
        for step in range(5):

            for layer_idx in range(24):

                K = randn(B, 2, 1, 64)
                V = randn(B, 2, 1, 64)

                old_K, old_V = expected[
                    layer_idx
                ]

                expected_K = torch.cat(
                    [old_K, K], dim=2
                )

                expected_V = torch.cat(
                    [old_V, V], dim=2
                )

                K_cache, V_cache = cache.update(
                    layer_idx, K, V
                )

                check_equal(
                    K_cache, expected_K
                )

                check_equal(
                    V_cache, expected_V
                )

                expected[layer_idx] = (
                    expected_K,
                    expected_V,
                )

            assert cache.seq_len == 38 + step

        # 检查24层缓存独立性
        for layer_idx in range(24):

            K, V = cache.get(layer_idx)

            expected_K, expected_V = expected[
                layer_idx
            ]

            check_equal(K, expected_K)
            check_equal(V, expected_V)

        expected_bytes = (
            24 * B * 2 * 42 * 64 * 2 * 2
        )

        assert cache.memory_bytes == expected_bytes

        print(
            f"PASS: Full 24-layer Cache B={B}"
        )

        cache.reset()

        assert cache.seq_len == 0
        assert cache.memory_bytes == 0

        print(f"PASS: Cache reset B={B}")


# ============================================================
# 非连续输入
# ============================================================

def test_non_contiguous():

    cache = make_cache(layers=1)

    K = randn(1, 37, 2, 64).transpose(1, 2)
    V = randn(1, 37, 2, 64).transpose(1, 2)

    assert not K.is_contiguous()
    assert not V.is_contiguous()

    K_cache, V_cache = cache.update(
        0, K, V
    )

    check_equal(K_cache, K)
    check_equal(V_cache, V)

    print("PASS: Non-contiguous input")


# ============================================================
# 非法输入与容量限制
# ============================================================

def test_invalid():

    cache = make_cache(
        layers=2,
        capacity=8,
    )

    K = randn(1, 2, 8, 64)
    V = randn(1, 2, 8, 64)

    expect_error(
        lambda: cache.get(0),
        RuntimeError,
    )

    expect_error(
        lambda: cache.update(2, K, V),
        IndexError,
    )

    expect_error(
        lambda: cache.update(
            0, K, V[:, :, :4, :]
        ),
        ValueError,
    )

    expect_error(
        lambda: cache.update(
            0, K.float(), V.float()
        ),
        ValueError,
    )

    expect_error(
        lambda: cache.update(
            0, K.cpu(), V.cpu()
        ),
        ValueError,
    )

    cache.update(0, K, V)

    expect_error(
        lambda: cache.seq_len,
        RuntimeError,
    )

    cache.update(1, K.clone(), V.clone())

    assert cache.seq_len == 8

    expect_error(
        lambda: cache.update(
            0,
            randn(1, 2, 1, 64),
            randn(1, 2, 1, 64),
        ),
        ValueError,
    )

    assert cache.seq_len == 8

    print("PASS: Invalid input and capacity checks")


# ============================================================
# 与自研 Decode Attention 集成
# ============================================================

def test_attention_integration():

    for B, S in [
        (1, 37),
        (1, 4096),
        (2, 128),
        (4, 128),
    ]:

        cache = make_cache(
            B=B,
            layers=1,
        )

        K = randn(B, 2, S, 64)
        V = randn(B, 2, S, 64)

        cache.update(0, K, V)

        new_K = randn(B, 2, 1, 64)
        new_V = randn(B, 2, 1, 64)

        K_cache, V_cache = cache.update(
            0, new_K, new_V
        )

        assert cache.seq_len == S + 1

        Q = randn(B, 14, 1, 64)

        actual = attention(
            Q,
            K_cache,
            V_cache,
            is_prefill=False,
        )

        # 独立构造参考 KV 数据
        ref_K = torch.cat(
            [K, new_K], dim=2
        )

        ref_V = torch.cat(
            [V, new_V], dim=2
        )

        ref_K = ref_K.float().repeat_interleave(
            7, dim=1
        )

        ref_V = ref_V.float().repeat_interleave(
            7, dim=1
        )

        scores = torch.matmul(
            Q.float(),
            ref_K.transpose(-1, -2),
        ) / 8.0

        expected = torch.matmul(
            torch.softmax(scores, dim=-1),
            ref_V,
        ).half()

        torch.testing.assert_close(
            actual,
            expected,
            atol=2e-3,
            rtol=5e-3,
        )

        print(
            f"PASS: Decode integration "
            f"B={B}, S={S + 1}"
        )


@torch.inference_mode()
def main():

    torch.manual_seed(2026)

    torch.backends.cuda.matmul.allow_tf32 = False

    test_full_cache()

    test_non_contiguous()

    test_invalid()

    test_attention_integration()

    torch.cuda.synchronize()

    print("\n================================")
    print("KV CACHE ALL CHECKS PASSED")
    print("================================")


if __name__ == "__main__":

    main()
