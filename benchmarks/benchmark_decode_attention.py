import argparse
import csv
import statistics
from pathlib import Path

import torch

from minillm.extension import get_extension


BATCH_SIZES = [1, 2, 4]

SEQ_LENGTHS = [
    16, 37, 64, 128,
    256, 512, 1024, 2048,
    4095, 4096, 4097, 8192
]

NUM_Q_HEADS = 14
NUM_KV_HEADS = 2
HEAD_DIM = 64

WARMUP = 50
WARM_ITERS = 100
COLD_ITERS = 30
REPEATS = 5

FLUSH_BYTES = 256 * 1024 * 1024


def make_inputs(B, S):
    Q = torch.randn(
        B, NUM_Q_HEADS, 1, HEAD_DIM,
        device="cuda",
        dtype=torch.float16
    )

    K = torch.randn(
        B, NUM_KV_HEADS, S, HEAD_DIM,
        device="cuda",
        dtype=torch.float16
    )

    V = torch.randn_like(K)

    return Q, K, V


def warmup(fn):
    for _ in range(WARMUP):
        fn()

    torch.cuda.synchronize()


def benchmark_warm_event(fn):
    warmup(fn)

    times = []

    for _ in range(REPEATS):
        start = torch.cuda.Event(
            enable_timing=True
        )

        end = torch.cuda.Event(
            enable_timing=True
        )

        start.record()

        for _ in range(WARM_ITERS):
            fn()

        end.record()
        end.synchronize()

        times.append(
            start.elapsed_time(end)
            * 1000 / WARM_ITERS
        )

    return statistics.median(times)


def benchmark_warm_graph(fn):
    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):
        for _ in range(WARMUP):
            fn()

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        for _ in range(WARM_ITERS):
            output = fn()

    for _ in range(3):
        graph.replay()

    torch.cuda.synchronize()

    times = []

    for _ in range(REPEATS):
        start = torch.cuda.Event(
            enable_timing=True
        )

        end = torch.cuda.Event(
            enable_timing=True
        )

        start.record()

        graph.replay()

        end.record()
        end.synchronize()

        times.append(
            start.elapsed_time(end)
            * 1000 / WARM_ITERS
        )

    return statistics.median(times)


def benchmark_cold_event(fn, flush_buffer):
    warmup(fn)

    start = torch.cuda.Event(
        enable_timing=True
    )

    end = torch.cuda.Event(
        enable_timing=True
    )

    times = []

    for i in range(COLD_ITERS):

        # Flush L2 Cache
        # 不计入算子执行时间

        flush_buffer.fill_(i % 127 + 1)

        start.record()

        fn()

        end.record()
        end.synchronize()

        times.append(
            start.elapsed_time(end) * 1000
        )

    return statistics.median(times)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        default="v0"
    )

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    module = get_extension()

    op = getattr(
        module,
        f"decode_attention_{args.version}"
    )

    flush_buffer = torch.empty(
        FLUSH_BYTES,
        device="cuda",
        dtype=torch.uint8
    )

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("GPU:", torch.cuda.get_device_name(0))
    print("Version:", args.version)
    print("L2 flush buffer: 256 MiB")
    print("Time unit: us")
    print()

    fields = [
        "version",
        "batch",
        "q_heads",
        "kv_heads",
        "head_dim",
        "seq_len",
        "warm_event_us",
        "warm_graph_us",
        "cold_event_us"
    ]

    with output_path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for B in BATCH_SIZES:
            for S in SEQ_LENGTHS:

                Q, K, V = make_inputs(B, S)

                def fn():
                    return op(Q, K, V)

                warm_event = benchmark_warm_event(
                    fn
                )

                warm_graph = benchmark_warm_graph(
                    fn
                )

                cold_event = benchmark_cold_event(
                    fn,
                    flush_buffer
                )

                writer.writerow({
                    "version": args.version,
                    "batch": B,
                    "q_heads": NUM_Q_HEADS,
                    "kv_heads": NUM_KV_HEADS,
                    "head_dim": HEAD_DIM,
                    "seq_len": S,
                    "warm_event_us": f"{warm_event:.6f}",
                    "warm_graph_us": f"{warm_graph:.6f}",
                    "cold_event_us": f"{cold_event:.6f}"
                })

                file.flush()

                print(
                    f"B={B} | S={S:5d} | "
                    f"Warm Event={warm_event:9.3f} us | "
                    f"Warm Graph={warm_graph:9.3f} us | "
                    f"Cold Event={cold_event:9.3f} us",
                    flush=True
                )

    print()
    print("CSV:", output_path)
    print("========== FULL BENCHMARK PASS ==========")


if __name__ == "__main__":
    main()
