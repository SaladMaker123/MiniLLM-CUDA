import argparse
import csv
import statistics
import time
from pathlib import Path

import torch
import transformers


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda"
DTYPE = torch.float16
MAX_SEQ_LEN = 8192
VOCAB_SIZE = 151936

RESULT_DIR = Path("results/task012/end_to_end")

CASES = [
    (1, 37, 128),
    (1, 256, 128),
    (1, 1024, 128),
    (1, 4096, 32),
    (4, 37, 128),
]

METRICS = [
    "ttft_ms",
    "tpot_ms",
    "total_ms",
    "throughput",
    "decode_throughput",
    "peak_memory_gib",
    "baseline_memory_gib",
    "extra_memory_gib",
]


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def load_backend(backend):
    if backend == "hf":
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=DTYPE,
            attn_implementation="sdpa",
        ).to(DEVICE).eval()

        def prefill(input_ids):
            out = model(
                input_ids=input_ids,
                use_cache=True,
                logits_to_keep=1,
            )
            return out.logits, out.past_key_values

        def decode(input_ids, cache):
            out = model(
                input_ids=input_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            return out.logits, out.past_key_values

    else:
        from minillm.model_weights import load_model_weights
        from minillm.model import MiniLLM

        weights, tokenizer = load_model_weights()

        model = MiniLLM(
            weights,
            max_seq_len=MAX_SEQ_LEN,
        )

        def prefill(input_ids):
            return model.prefill(input_ids)

        def decode(input_ids, cache):
            return model.decode(input_ids, cache), cache

    return prefill, decode


@torch.inference_mode()
def run_once(prefill, decode, input_ids, N):
    B = input_ids.shape[0]

    torch.cuda.synchronize()

    baseline_memory = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    generated = []

    # 开始端到端计时
    start = time.perf_counter()

    # Prefill
    logits, cache = prefill(input_ids)

    # 第一个生成 Token
    next_token = logits[:, -1, :].argmax(
        dim=-1,
        keepdim=True,
    )

    generated.append(next_token)

    torch.cuda.synchronize()

    first_token_time = time.perf_counter()

    # 连续 Decode
    for _ in range(N - 1):
        logits, cache = decode(next_token, cache)

        next_token = logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )

        generated.append(next_token)

    output = torch.cat(generated, dim=1)

    torch.cuda.synchronize()

    end = time.perf_counter()

    peak_memory = torch.cuda.max_memory_allocated()

    assert output.shape == (B, N)

    ttft = first_token_time - start
    decode_time = end - first_token_time
    total_time = end - start

    gib = 1024 ** 3

    return {
        "ttft_ms": ttft * 1000,
        "tpot_ms": decode_time * 1000 / (N - 1),
        "total_ms": total_time * 1000,
        "throughput": B * N / total_time,
        "decode_throughput": B * (N - 1) / decode_time,
        "peak_memory_gib": peak_memory / gib,
        "baseline_memory_gib": baseline_memory / gib,
        "extra_memory_gib": (
            peak_memory - baseline_memory
        ) / gib,
    }


def print_result(row):
    print(
        f"B={row['batch']}, "
        f"S={row['prompt_len']}, "
        f"N={row['new_tokens']} | "
        f"TTFT={row['ttft_ms']:.3f} ms | "
        f"TPOT={row['tpot_ms']:.3f} ms | "
        f"Total={row['total_ms']:.3f} ms | "
        f"Throughput={row['throughput']:.3f} tok/s | "
        f"Decode={row['decode_throughput']:.3f} tok/s | "
        f"Peak={row['peak_memory_gib']:.3f} GiB"
    )


def benchmark(backend, warmup, repeat):
    print("=" * 70)
    print("Backend:", backend)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Transformers:", transformers.__version__)
    print("=" * 70)

    prefill, decode = load_backend(backend)

    raw_rows = []
    summary_rows = []

    for case_idx, (B, S, N) in enumerate(CASES):

        # 两个后端使用完全相同的输入 Token
        generator = torch.Generator(device="cpu")
        generator.manual_seed(2026 + case_idx)

        input_ids = torch.randint(
            0,
            VOCAB_SIZE,
            (B, S),
            generator=generator,
            dtype=torch.long,
        ).to(DEVICE)

        print(f"\nWarmup: B={B}, S={S}, N={N}")

        for _ in range(warmup):
            run_once(
                prefill, decode, input_ids, N
            )

        case_rows = []

        for r in range(repeat):
            metrics = run_once(
                prefill, decode, input_ids, N
            )

            row = {
                "backend": backend,
                "batch": B,
                "prompt_len": S,
                "new_tokens": N,
                "repeat": r + 1,
                **metrics,
            }

            raw_rows.append(row)
            case_rows.append(row)

            print(f"Repeat {r + 1}/{repeat}: ", end="")
            print_result(row)

        summary = {
            "backend": backend,
            "batch": B,
            "prompt_len": S,
            "new_tokens": N,
        }

        for metric in METRICS:
            summary[metric] = statistics.median(
                row[metric] for row in case_rows
            )

        summary_rows.append(summary)

        print("MEDIAN: ", end="")
        print_result(summary)

        # 每组测试完成后及时保存
        save_csv(
            RESULT_DIR / f"{backend}_raw.csv",
            raw_rows,
        )

        save_csv(
            RESULT_DIR / f"{backend}_summary.csv",
            summary_rows,
        )

        del input_ids

        torch.cuda.synchronize()

    print(f"\n{backend.upper()} BENCHMARK COMPLETED")


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def case_key(row):
    return (
        int(row["batch"]),
        int(row["prompt_len"]),
        int(row["new_tokens"]),
    )


def compare():
    hf_rows = read_csv(
        RESULT_DIR / "hf_summary.csv"
    )

    mini_rows = read_csv(
        RESULT_DIR / "minillm_summary.csv"
    )

    hf_map = {
        case_key(row): row for row in hf_rows
    }

    mini_map = {
        case_key(row): row for row in mini_rows
    }

    assert set(hf_map) == set(CASES)
    assert set(mini_map) == set(CASES)

    rows = []

    for B, S, N in CASES:
        hf = hf_map[(B, S, N)]
        mini = mini_map[(B, S, N)]

        row = {
            "batch": B,
            "prompt_len": S,
            "new_tokens": N,
        }

        for metric in METRICS:
            row[f"hf_{metric}"] = float(hf[metric])
            row[f"minillm_{metric}"] = float(mini[metric])

        row["ttft_speedup"] = (
            float(hf["ttft_ms"])
            / float(mini["ttft_ms"])
        )

        row["tpot_speedup"] = (
            float(hf["tpot_ms"])
            / float(mini["tpot_ms"])
        )

        row["total_speedup"] = (
            float(hf["total_ms"])
            / float(mini["total_ms"])
        )

        row["throughput_speedup"] = (
            float(mini["throughput"])
            / float(hf["throughput"])
        )

        row["decode_speedup"] = (
            float(mini["decode_throughput"])
            / float(hf["decode_throughput"])
        )

        row["memory_reduction_pct"] = (
            1
            - float(mini["peak_memory_gib"])
            / float(hf["peak_memory_gib"])
        ) * 100

        rows.append(row)

    save_csv(
        RESULT_DIR / "comparison.csv",
        rows,
    )

    print("\n" + "=" * 100)
    print("END-TO-END PERFORMANCE COMPARISON")
    print("=" * 100)

    for row in rows:
        print(
            f"B={row['batch']}, "
            f"S={row['prompt_len']}, "
            f"N={row['new_tokens']}"
        )

        print(
            f"  TTFT: "
            f"{row['hf_ttft_ms']:.3f} -> "
            f"{row['minillm_ttft_ms']:.3f} ms "
            f"({row['ttft_speedup']:.3f}x)"
        )

        print(
            f"  TPOT: "
            f"{row['hf_tpot_ms']:.3f} -> "
            f"{row['minillm_tpot_ms']:.3f} ms "
            f"({row['tpot_speedup']:.3f}x)"
        )

        print(
            f"  Total: "
            f"{row['hf_total_ms']:.3f} -> "
            f"{row['minillm_total_ms']:.3f} ms "
            f"({row['total_speedup']:.3f}x)"
        )

        print(
            f"  Throughput: "
            f"{row['hf_throughput']:.3f} -> "
            f"{row['minillm_throughput']:.3f} tok/s "
            f"({row['throughput_speedup']:.3f}x)"
        )

        print(
            f"  Decode: "
            f"{row['hf_decode_throughput']:.3f} -> "
            f"{row['minillm_decode_throughput']:.3f} tok/s "
            f"({row['decode_speedup']:.3f}x)"
        )

        print(
            f"  Peak Memory: "
            f"{row['hf_peak_memory_gib']:.3f} -> "
            f"{row['minillm_peak_memory_gib']:.3f} GiB"
        )

        print()

    print("END-TO-END BENCHMARK ALL COMPLETED")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        choices=["hf", "minillm", "compare"],
        required=True,
    )

    parser.add_argument(
        "--warmup", type=int, default=2
    )

    parser.add_argument(
        "--repeat", type=int, default=3
    )

    args = parser.parse_args()

    assert args.warmup >= 1
    assert args.repeat >= 1

    if args.backend == "compare":
        compare()
    else:
        benchmark(
            args.backend,
            args.warmup,
            args.repeat,
        )


if __name__ == "__main__":
    main()
