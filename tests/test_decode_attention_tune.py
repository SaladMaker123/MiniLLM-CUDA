import itertools

import torch

from minillm.extension import decode_attention_tune


SPLIT_VALUES = [16, 32, 64, 128]

REDUCE_VALUES = [64, 128, 256]

TILE_ALIGNED_VALUES = [False, True]

BATCH_VALUES = [1, 2, 4]

SEQ_VALUES = [
    16,
    37,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4095,
    4096,
    4097,
    8192,
]

ATOL = 2e-3
RTOL = 5e-3


def reference_attention(Q, K, V):

    group_size = Q.shape[1] // K.shape[1]

    K = K.float().repeat_interleave(
        group_size, dim=1
    )

    V = V.float().repeat_interleave(
        group_size, dim=1
    )

    scores = torch.matmul(
        Q.float(),
        K.transpose(-1, -2)
    ) / (Q.shape[-1] ** 0.5)

    weights = torch.softmax(
        scores, dim=-1
    )

    return torch.matmul(
        weights, V
    ).half()


@torch.inference_mode()
def main():

    torch.manual_seed(2026)

    torch.backends.cuda.matmul.allow_tf32 = False

    configs = list(itertools.product(
        SPLIT_VALUES,
        REDUCE_VALUES,
        TILE_ALIGNED_VALUES,
    ))

    total = 0

    for B in BATCH_VALUES:
        for S in SEQ_VALUES:

            Q = torch.randn(
                B, 14, 1, 64,
                device="cuda",
                dtype=torch.float16,
            )

            K = torch.randn(
                B, 2, S, 64,
                device="cuda",
                dtype=torch.float16,
            )

            V = torch.randn_like(K)

            expected = reference_attention(
                Q, K, V
            )

            for split, reduce, aligned in configs:

                actual = decode_attention_tune(
                    Q,
                    K,
                    V,
                    split,
                    reduce,
                    aligned,
                )

                torch.cuda.synchronize()

                try:

                    torch.testing.assert_close(
                        actual,
                        expected,
                        atol=ATOL,
                        rtol=RTOL,
                    )

                except AssertionError as exc:

                    raise AssertionError(
                        f"FAILED: B={B}, S={S}, "
                        f"split={split}, reduce={reduce}, "
                        f"tile_aligned={aligned}\n{exc}"
                    ) from exc

                total += 1

            print(
                f"PASS: B={B}, S={S}, "
                f"all {len(configs)} configurations",
                flush=True,
            )

    print("=" * 60)
    print(f"Passed: {total}")
    print("Decode Attention Tune CONFIG CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
