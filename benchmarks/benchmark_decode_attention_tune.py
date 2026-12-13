import argparse
import csv
import itertools
import random
import statistics
from pathlib import Path

import torch

from minillm.extension import (
    get_extension,
    decode_attention_tune,
)


# ============================================================
# 参数搜索范围
# ============================================================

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

WARMUP = 50
ITERS = 100
REPEATS = 5

H_Q = 14
H_KV = 2
HEAD_DIM = 64


# ============================================================
# CUDA Graph 性能测试
# ============================================================

def benchmark_graph(fn, stream):

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    # Warmup
    with torch.cuda.stream(stream):

        for _ in range(WARMUP):
            output = fn()

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    del output

    # CUDA Graph Capture
    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(
        graph,
        stream=stream,
    ):

        for _ in range(ITERS):
            output = fn()

    # Graph Warmup
    for _ in range(3):
        graph.replay()

    torch.cuda.synchronize()

    start = torch.cuda.Event(
        enable_timing=True
    )

    end = torch.cuda.Event(
        enable_timing=True
    )

    samples = []

    # 正式计时
    for _ in range(REPEATS):

        start.record()

        graph.replay()

        end.record()

        end.synchronize()

        elapsed_us = (
            start.elapsed_time(end)
            * 1000.0
            / ITERS
        )

        samples.append(elapsed_us)

    result = {
        "warm_graph_us": statistics.median(samples),
        "min_us": min(samples),
        "max_us": max(samples),
    }

    del output
    del graph

    return result


# ============================================================
# CSV 输出
# ============================================================

def write_csv(path, rows):

    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 主测试流程
# ============================================================

@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        default="results/decode_attention/tune",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.manual_seed(2026)

    random.seed(2026)

    torch.backends.cuda.matmul.allow_tf32 = False

    get_extension()

    device_name = torch.cuda.get_device_name(0)

    configs = list(
        itertools.product(
            SPLIT_VALUES,
            REDUCE_VALUES,
            TILE_ALIGNED_VALUES,
        )
    )

    stream = torch.cuda.Stream()

    all_results = []
    best_results = []
    top3_results = []

    total_cases = (
        len(BATCH_VALUES)
        * len(SEQ_VALUES)
        * len(configs)
    )

    completed = 0

    print("=" * 80)
    print("Decode Attention Final Tune")
    print(f"GPU: {device_name}")
    print(f"Configurations: {len(configs)}")
    print(f"Total cases: {total_cases}")
    print("=" * 80)

    for B in BATCH_VALUES:

        for S in SEQ_VALUES:

            Q = torch.randn(
                B,
                H_Q,
                1,
                HEAD_DIM,
                device="cuda",
                dtype=torch.float16,
            )

            K = torch.randn(
                B,
                H_KV,
                S,
                HEAD_DIM,
                device="cuda",
                dtype=torch.float16,
            )

            V = torch.randn_like(K)

            shape_results = []

            # 打乱配置测试顺序，减少固定顺序的影响
            shape_configs = configs.copy()

            random.shuffle(shape_configs)

            for split, reduce, aligned in shape_configs:

                def fn():
                    return decode_attention_tune(
                        Q,
                        K,
                        V,
                        split,
                        reduce,
                        aligned,
                    )

                timing = benchmark_graph(
                    fn,
                    stream,
                )

                row = {
                    "batch": B,
                    "seq_len": S,
                    "split_kv": split,
                    "reduce_block_size": reduce,
                    "tile_aligned": int(aligned),
                    "partition": (
                        "tile"
                        if aligned
                        else "row"
                    ),
                    "warm_graph_us": round(
                        timing["warm_graph_us"],
                        6,
                    ),
                    "min_us": round(
                        timing["min_us"],
                        6,
                    ),
                    "max_us": round(
                        timing["max_us"],
                        6,
                    ),
                }

                shape_results.append(row)

                all_results.append(row)

                completed += 1

            # 按照 Warm Graph 耗时排序
            shape_results.sort(
                key=lambda x: x["warm_graph_us"]
            )

            best = shape_results[0].copy()

            best_results.append(best)

            for rank, item in enumerate(
                shape_results[:3],
                start=1,
            ):

                top = item.copy()

                top["rank"] = rank

                top["relative_to_best"] = round(
                    item["warm_graph_us"]
                    / best["warm_graph_us"],
                    6,
                )

                top3_results.append(top)

            print(
                f"[{completed:3d}/{total_cases}] "
                f"B={B}, S={S:5d} | "
                f"split={best['split_kv']:3d}, "
                f"reduce={best['reduce_block_size']:3d}, "
                f"partition={best['partition']:4s} | "
                f"{best['warm_graph_us']:.3f} us",
                flush=True,
            )

            # 每完成一个输入形状就保存结果
            write_csv(
                output_dir / "tune_all_results.csv",
                all_results,
            )

            write_csv(
                output_dir / "tune_best_results.csv",
                best_results,
            )

            write_csv(
                output_dir / "tune_top3_results.csv",
                top3_results,
            )

            del Q, K, V

    assert completed == total_cases

    print("=" * 80)
    print(f"Completed: {completed}/{total_cases}")
    print("Decode Attention Final Tune BENCHMARK COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
