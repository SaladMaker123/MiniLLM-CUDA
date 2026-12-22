import argparse
import csv
import json
import statistics
from pathlib import Path

import torch
import transformers

from benchmark_end_to_end import CASES, run_once


METRICS = [
    "ttft_ms",
    "tpot_ms",
    "total_ms",
    "throughput",
    "decode_throughput",
    "memory_gib",
]

BACKENDS = [
    "hf",
    "minillm",
    "native",
]


def save_csv(path, rows):
    if not rows:
        raise RuntimeError("Empty benchmark results")

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def prepare(model_dir, result_dir):
    input_dir = result_dir / "inputs"

    input_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads(
        (model_dir / "config.json").read_text()
    )

    vocab_size = config["vocab_size"]

    # 与旧端到端 Benchmark 保持相同随机种子
    for i, (B, S, N) in enumerate(CASES):
        generator = torch.Generator(device="cpu")

        generator.manual_seed(2026 + i)

        ids = torch.randint(
            0,
            vocab_size,
            (B, S),
            generator=generator,
            dtype=torch.long,
        )

        ids.numpy().tofile(
            input_dir / f"case_{i}.bin"
        )

        print(
            f"[PASS] Shared input "
            f"B={B} S={S} N={N}"
        )

    print("[PASS] All shared inputs prepared")


def benchmark(
    backend,
    model_dir,
    result_dir,
    warmup,
    repeat,
):
    print(f"Backend: {backend}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"Transformers: {transformers.__version__}")

    if backend == "hf":
        from transformers import AutoModelForCausalLM

        hf_model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=torch.float16,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to("cuda").eval()

    else:
        from minillm.model_weights import load_model_weights
        from minillm.model import MiniLLM

        weights, _ = load_model_weights(
            model_id=str(model_dir),
            device="cuda",
        )

    rows = []

    for i, (B, S, N) in enumerate(CASES):
        capacity = S + N - 1

        print(
            f"\n========== {backend.upper()} CASE ==========\n"
            f"B={B} S={S} N={N} Capacity={capacity}",
            flush=True,
        )

        if backend == "hf":
            def prefill(ids):
                result = hf_model(
                    input_ids=ids,
                    use_cache=True,
                    logits_to_keep=1,
                )

                return result.logits, result.past_key_values

            def decode(ids, cache):
                result = hf_model(
                    input_ids=ids,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )

                return result.logits, result.past_key_values

        else:
            model = MiniLLM(
                weights,
                max_seq_len=capacity,
            )

            def prefill(ids):
                return model.prefill(ids)

            def decode(ids, cache):
                return model.decode(ids, cache), cache

        # 读取与 Native 完全相同的输入
        input_ids = torch.from_file(
            str(result_dir / "inputs" / f"case_{i}.bin"),
            shared=False,
            size=B * S,
            dtype=torch.long,
        ).reshape(B, S).to("cuda")

        with torch.inference_mode():
            print(f"Warmup: {warmup}", flush=True)

            for _ in range(warmup):
                run_once(
                    prefill,
                    decode,
                    input_ids,
                    N,
                )

            for r in range(repeat):
                metrics = run_once(
                    prefill,
                    decode,
                    input_ids,
                    N,
                )

                row = {
                    "backend": backend,
                    "batch": B,
                    "prompt_len": S,
                    "new_tokens": N,
                    "repeat": r + 1,
                    "ttft_ms": metrics["ttft_ms"],
                    "tpot_ms": metrics["tpot_ms"],
                    "total_ms": metrics["total_ms"],
                    "throughput": metrics["throughput"],
                    "decode_throughput": metrics[
                        "decode_throughput"
                    ],
                    "memory_gib": metrics[
                        "peak_memory_gib"
                    ],
                    "memory_kind": "torch_peak_allocated",
                    "session_setup_ms": "",
                }

                rows.append(row)

                print(
                    f"Repeat {r + 1}/{repeat}"
                    f" | TTFT={row['ttft_ms']:.3f} ms"
                    f" | TPOT={row['tpot_ms']:.3f} ms"
                    f" | Total={row['total_ms']:.3f} ms"
                    f" | Throughput={row['throughput']:.3f} tok/s"
                    f" | Memory={row['memory_gib']:.3f} GiB",
                    flush=True,
                )

                save_csv(
                    result_dir / f"{backend}_raw.csv",
                    rows,
                )

        del input_ids

        if backend == "minillm":
            del model

        torch.cuda.synchronize()

    print(f"========== {backend.upper()} BENCHMARK COMPLETED ==========")


def compare(result_dir, repeat):
    all_rows = {}

    for backend in BACKENDS:
        path = result_dir / f"{backend}_raw.csv"

        with path.open() as file:
            all_rows[backend] = list(csv.DictReader(file))

        assert len(all_rows[backend]) == len(CASES) * repeat

    summaries = []
    comparisons = []

    print("\n========== FINAL PERFORMANCE COMPARISON ==========")

    for B, S, N in CASES:
        print(
            f"\nB={B}, S={S}, N={N}"
        )

        print(
            f"{'Backend':<15}"
            f"{'TTFT(ms)':>12}"
            f"{'TPOT(ms)':>12}"
            f"{'Total(ms)':>14}"
            f"{'Tokens/s':>14}"
            f"{'Mem(GiB)':>12}"
        )

        summaries_by_backend = {}

        for backend in BACKENDS:
            rows = [
                row
                for row in all_rows[backend]
                if (
                    int(row["batch"]),
                    int(row["prompt_len"]),
                    int(row["new_tokens"]),
                ) == (B, S, N)
            ]

            assert len(rows) == repeat

            case_summary = {
                "backend": backend,
                "batch": B,
                "prompt_len": S,
                "new_tokens": N,
            }

            for metric in METRICS:
                case_summary[metric] = statistics.median(
                    float(row[metric])
                    for row in rows
                )

            case_summary["memory_kind"] = rows[0]["memory_kind"]

            case_summary["session_setup_ms"] = (
                float(rows[0]["session_setup_ms"])
                if backend == "native"
                else ""
            )

            summaries.append(case_summary)

            summaries_by_backend[backend] = case_summary

            print(
                f"{backend:<15}"
                f"{case_summary['ttft_ms']:>12.3f}"
                f"{case_summary['tpot_ms']:>12.3f}"
                f"{case_summary['total_ms']:>14.3f}"
                f"{case_summary['throughput']:>14.3f}"
                f"{case_summary['memory_gib']:>12.3f}"
            )

        hf = summaries_by_backend["hf"]
        mini = summaries_by_backend["minillm"]
        native = summaries_by_backend["native"]

        comparison = {
            "batch": B,
            "prompt_len": S,
            "new_tokens": N,
        }

        for backend, summary in summaries_by_backend.items():
            for metric in METRICS:
                comparison[f"{backend}_{metric}"] = summary[metric]

        for baseline, summary in [
            ("hf", hf),
            ("minillm", mini),
        ]:
            for metric in [
                "ttft_ms",
                "tpot_ms",
                "total_ms",
            ]:
                comparison[f"native_vs_{baseline}_{metric}_speedup"] = (
                    summary[metric] / native[metric]
                )

            comparison[
                f"native_vs_{baseline}_throughput_speedup"
            ] = native["throughput"] / summary["throughput"]

        print(
            "Native vs HF: "
            f"TTFT {hf['ttft_ms'] / native['ttft_ms']:.3f}x | "
            f"TPOT {hf['tpot_ms'] / native['tpot_ms']:.3f}x | "
            f"Total {hf['total_ms'] / native['total_ms']:.3f}x"
        )

        print(
            "Native vs MiniLLM: "
            f"TTFT {mini['ttft_ms'] / native['ttft_ms']:.3f}x | "
            f"TPOT {mini['tpot_ms'] / native['tpot_ms']:.3f}x | "
            f"Total {mini['total_ms'] / native['total_ms']:.3f}x"
        )

        print(
            f"Native session setup: "
            f"{native['session_setup_ms']:.3f} ms"
        )

        comparisons.append(comparison)

    save_csv(
        result_dir / "summary.csv",
        summaries,
    )

    save_csv(
        result_dir / "comparison.csv",
        comparisons,
    )

    print("\nMemory accounting:")
    print("HF/MiniLLM: PyTorch peak allocated memory")
    print("Native: tracked GPU tensor and workspace allocations")

    print(f"\nResults saved to: {result_dir}")
    print("========== ALL BENCHMARKS COMPLETED ==========")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        required=True,
        choices=[
            "prepare",
            "hf",
            "minillm",
            "compare",
        ],
    )

    parser.add_argument(
        "--model-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--result-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--repeat",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    assert args.warmup >= 2
    assert args.repeat >= 1

    args.result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.backend == "prepare":
        prepare(
            args.model_dir,
            args.result_dir,
        )

    elif args.backend == "compare":
        compare(
            args.result_dir,
            args.repeat,
        )

    else:
        benchmark(
            args.backend,
            args.model_dir,
            args.result_dir,
            args.warmup,
            args.repeat,
        )


if __name__ == "__main__":
    main()
