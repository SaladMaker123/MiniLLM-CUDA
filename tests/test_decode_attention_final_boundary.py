import math

import torch

from minillm.extension import decode_attention_final

from test_decode_attention_tune import reference_attention


BATCH_VALUES = [1, 2, 4]

SEQ_VALUES = [
    1,
    31, 32, 33,
    47, 48, 49,
    255, 256, 257,
    511, 512, 513,
    1023, 1024, 1025,
    2047, 2048, 2049,
    3071, 3072, 3073,
    4095, 4096, 4097,
    4160, 4161,
    8191, 8192, 8193,
]

ATOL = 2e-3
RTOL = 5e-3


def make_tensor(shape, offset):

    if offset == 0:
        return torch.randn(
            shape,
            device="cuda",
            dtype=torch.float16,
        )

    count = math.prod(shape)

    storage = torch.randn(
        count + offset,
        device="cuda",
        dtype=torch.float16,
    )

    return storage[
        offset:offset + count
    ].view(shape)


@torch.inference_mode()
def main():

    torch.manual_seed(2026)

    torch.backends.cuda.matmul.allow_tf32 = False

    total = 0

    for B in BATCH_VALUES:

        for S in SEQ_VALUES:

            # 普通对齐输入和非16字节对齐输入
            for misaligned in [False, True]:

                Q = make_tensor(
                    (B, 14, 1, 64),
                    1 if misaligned else 0,
                )

                K = make_tensor(
                    (B, 2, S, 64),
                    3 if misaligned else 0,
                )

                V = make_tensor(
                    (B, 2, S, 64),
                    7 if misaligned else 0,
                )

                expected = reference_attention(
                    Q, K, V
                )

                actual = decode_attention_final(
                    Q, K, V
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
                        f"misaligned={misaligned}\n{exc}"
                    ) from exc

                total += 1

            print(
                f"PASS: B={B}, S={S}, "
                f"aligned and misaligned",
                flush=True,
            )

    print("=" * 60)
    print(f"Boundary tests passed: {total}")
    print("Decode Attention Final BOUNDARY CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
