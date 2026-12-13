import argparse
import math
import torch

from minillm.extension import decode_attention_final


torch.manual_seed(42)

torch.backends.cuda.matmul.allow_tf32 = False

DEVICE = "cuda"
DTYPE = torch.float16
HEAD_DIM = 64

ATOL = 2e-3
RTOL = 5e-3

PASS_COUNT = 0


@torch.no_grad()
def reference(Q, K, V):
    group = Q.size(1) // K.size(1)

    q = Q.float()

    k = K.float().repeat_interleave(group, dim=1)
    v = V.float().repeat_interleave(group, dim=1)

    score = torch.matmul(
        q, k.transpose(-2, -1)
    ) / math.sqrt(Q.size(-1))

    probability = torch.softmax(score, dim=-1)

    return torch.matmul(probability, v).half()


def make_tensor(shape, offset=0):
    if offset == 0:
        return torch.randn(
            shape,
            device=DEVICE,
            dtype=DTYPE
        )

    storage = torch.randn(
        math.prod(shape) + offset,
        device=DEVICE,
        dtype=DTYPE
    )

    return storage[offset:].view(shape)


@torch.no_grad()
def check(Q, K, V, name):
    global PASS_COUNT

    expected = reference(Q, K, V)

    actual = decode_attention_final(Q, K, V)

    torch.cuda.synchronize()

    assert actual.shape == Q.shape
    assert actual.dtype == DTYPE
    assert actual.device == Q.device
    assert actual.is_contiguous()
    assert torch.isfinite(actual).all().item()

    error = (
        actual.float() - expected.float()
    ).abs()

    max_error = error.max().item()
    mean_error = error.mean().item()

    torch.testing.assert_close(
        actual,
        expected,
        atol=ATOL,
        rtol=RTOL
    )

    PASS_COUNT += 1

    print(
        f"PASS | {name:45s} | "
        f"max_abs={max_error:.6e} | "
        f"mean_abs={mean_error:.6e}",
        flush=True
    )


def check_shape(B, HQ, HKV, S, offset=0):
    Q = make_tensor(
        (B, HQ, 1, HEAD_DIM), offset
    )

    K = make_tensor(
        (B, HKV, S, HEAD_DIM), offset
    )

    V = make_tensor(
        (B, HKV, S, HEAD_DIM), offset
    )

    check(
        Q, K, V,
        f"B={B}, HQ={HQ}, HKV={HKV}, "
        f"S={S}, offset={offset}"
    )


def normal_tests(quick=False):
    if quick:
        lengths = [
            1, 7, 31, 32, 33,
            63, 64, 65, 255, 257,
            4097
        ]

        configs = [
            (1, 14, 2),
            (2, 8, 2),
        ]
    else:
        lengths = [
            1, 2, 3, 7,
            15, 16, 17,
            31, 32, 33, 37,
            63, 64, 65,
            127, 128, 129,
            255, 256, 257,
            511, 512, 513,
            1023, 1024, 1025,
            2047, 2048, 2049,
            4095, 4096, 4097, 4098,
            8191, 8192, 8193,
        ]

        configs = [
            (1, 14, 2),
            (2, 14, 2),
            (1, 8, 8),
            (1, 8, 1),
            (1, 8, 2),
            (2, 12, 3),
            (4, 4, 2),
        ]

    for B, HQ, HKV in configs:
        for S in lengths:
            check_shape(B, HQ, HKV, S)


def special_tests(quick=False):
    lengths = (
        [1, 33, 4097]
        if quick else
        [1, 7, 33, 257, 1025, 4097, 8193]
    )

    for S in lengths:
        Q = make_tensor((1, 14, 1, 64))
        K = make_tensor((1, 2, S, 64))
        V = make_tensor((1, 2, S, 64))

        check(
            torch.zeros_like(Q), K, V,
            f"zero Q, S={S}"
        )

        check(
            Q, torch.zeros_like(K), V,
            f"zero K, S={S}"
        )

        check(
            Q, K, torch.zeros_like(V),
            f"zero V, S={S}"
        )

        check(
            Q, K, torch.ones_like(V),
            f"constant V, S={S}"
        )

        check(
            Q * 10, K * 10, V,
            f"large logits, S={S}"
        )

        check(
            Q * 0.001, K * 0.001, V,
            f"small logits, S={S}"
        )

        check_shape(1, 14, 2, S, offset=1)

        if not quick:
            check_shape(2, 14, 2, S, offset=3)
            check_shape(1, 14, 2, S, offset=7)


def invalid_tests():
    global PASS_COUNT

    Q = make_tensor((1, 14, 1, 64))
    K = make_tensor((1, 2, 33, 64))
    V = make_tensor((1, 2, 33, 64))

    cases = [
        (
            "CPU tensor",
            (Q.cpu(), K, V),
            "must be CUDA tensors"
        ),
        (
            "wrong dtype",
            (Q.float(), K, V),
            "FP16 dtype"
        ),
        (
            "wrong rank",
            (Q.squeeze(2), K, V),
            "4-dimensional"
        ),
        (
            "wrong Q length",
            (Q.repeat(1, 1, 2, 1), K, V),
            "sequence length 1"
        ),
        (
            "mismatched K V",
            (Q, K, V[:, :, :-1, :].contiguous()),
            "identical shapes"
        ),
        (
            "wrong head dimension",
            (
                Q[..., :32].contiguous(),
                K[..., :32].contiguous(),
                V[..., :32].contiguous()
            ),
            "dimension must be 64"
        ),
        (
            "invalid GQA ratio",
            (Q[:, :13].contiguous(), K, V),
            "divisible by KV heads"
        ),
        (
            "noncontiguous tensor",
            (
                Q,
                K.transpose(-1, -2).contiguous()
                    .transpose(-1, -2),
                V
            ),
            "must be contiguous"
        ),
        (
            "empty KV cache",
            (
                Q,
                K[:, :, :0].contiguous(),
                V[:, :, :0].contiguous()
            ),
            "dimensions must be positive"
        ),
        (
            "mismatched batch size",
            (
                Q.repeat(2, 1, 1, 1),
                K,
                V
            ),
            "Batch sizes must match"
        ),
    ]

    for name, args, message in cases:
        try:
            decode_attention_final(*args)

        except RuntimeError as error:
            assert message in str(error), str(error)

            PASS_COUNT += 1

            print(
                f"PASS | invalid input: {name}",
                flush=True
            )
        else:
            raise AssertionError(
                f"Invalid input accepted: {name}"
            )


def stream_tests():
    Q = make_tensor((2, 14, 1, 64))
    K = make_tensor((2, 2, 4097, 64))
    V = make_tensor((2, 2, 4097, 64))

    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):
        check(
            Q, K, V,
            "non-default CUDA stream"
        )

    stream.synchronize()


def graph_tests():
    global PASS_COUNT

    for S in [33, 4097]:
        Q = make_tensor((1, 14, 1, 64))
        K = make_tensor((1, 2, S, 64))
        V = make_tensor((1, 2, S, 64))

        expected = reference(Q, K, V)

        warmup_stream = torch.cuda.Stream()

        warmup_stream.wait_stream(
            torch.cuda.current_stream()
        )

        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                decode_attention_final(Q, K, V)

        torch.cuda.current_stream().wait_stream(
            warmup_stream
        )

        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(graph):
            actual = decode_attention_final(Q, K, V)

        for _ in range(3):
            graph.replay()

        torch.cuda.synchronize()

        torch.testing.assert_close(
            actual,
            expected,
            atol=ATOL,
            rtol=RTOL
        )

        PASS_COUNT += 1

        print(
            f"PASS | CUDA Graph, S={S}",
            flush=True
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "normal", "special",
            "invalid", "stream", "graph", "all"
        ],
        default="all"
    )

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    args = parser.parse_args()

    print("GPU:", torch.cuda.get_device_name(0))
    print("Mode:", args.mode)
    print("Quick:", args.quick)

    if args.mode in ("normal", "all"):
        normal_tests(args.quick)

    if args.mode in ("special", "all"):
        special_tests(args.quick)

    if args.mode in ("invalid", "all"):
        invalid_tests()

    if args.mode in ("stream", "all"):
        stream_tests()

    if args.mode in ("graph", "all"):
        graph_tests()

    print()
    print(f"Total passed: {PASS_COUNT}")
    print("========== ALL TESTS PASSED ==========")


if __name__ == "__main__":
    main()
