import csv
import importlib
import statistics

from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from minillm.model_weights import load_model_weights
from minillm.model_ops import linear
from minillm.model import MiniLLM

from benchmark_end_to_end import run_once


RESULT_DIR = Path("results/task012/small_m")

MODES = ["gemm", "gemv", "torch"]

decoder_module = importlib.import_module(
    "minillm.decoder_layer"
)


def linear_gemm(X, W):
    return linear(X, W)


def linear_gemv(X, W):
    # 每个样本分别调用自研 GEMV
    outputs = [
        linear(X[b:b + 1].contiguous(), W)
        for b in range(X.shape[0])
    ]

    return torch.cat(outputs, dim=0)


def linear_torch(X, W):
    return F.linear(X, W)


METHODS = {
    "gemm": linear_gemm,
    "gemv": linear_gemv,
    "torch": linear_torch,
}


def compare(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype

    a = actual.float()
    e = expected.float()

    assert torch.isfinite(a).all().item()

    diff = a - e

    rel_l2 = (
        diff.norm()
        / e.norm().clamp_min(1e-8)
    ).item()

    scaled_max = (
        diff.abs().max()
        / e.abs().max().clamp_min(1e-8)
    ).item()

    return rel_l2, scaled_max


def save_csv(name, rows):
    with (RESULT_DIR / name).open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def micro_benchmark(weights):
    inputs = [
        torch.randn(
            (4, 1, 4864),
            device="cuda",
            dtype=torch.float16,
        )
        for _ in weights.layers
    ]

    matrices = [
        layer.down_weight
        for layer in weights.layers
    ]

    # 全部24层数值检查
    for mode in MODES:
        fn = METHODS[mode]

        max_rel = 0.0
        max_scaled = 0.0

        for X, W in zip(inputs, matrices):
            actual = fn(X, W)
            expected = F.linear(X, W)

            rel, scaled = compare(actual, expected)

            max_rel = max(max_rel, rel)
            max_scaled = max(max_scaled, scaled)

        assert max_rel <= 0.005
        assert max_scaled <= 0.01

        print(
            f"PASS: {mode}, "
            f"rel_l2={max_rel:.6f}, "
            f"scaled_max={max_scaled:.6f}"
        )

    def sweep(fn, rounds):
        for _ in range(rounds):
            for X, W in zip(inputs, matrices):
                fn(X, W)

    # 预热
    for mode in MODES:
        sweep(METHODS[mode], 3)

    torch.cuda.synchronize()

    samples = {mode: [] for mode in MODES}

    rounds = 10
    repeat = 5

    # 交错测试，减少固定执行顺序的影响
    for r in range(repeat):
        order = MODES[r % 3:] + MODES[:r % 3]

        for mode in order:
            torch.cuda.synchronize()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()

            sweep(METHODS[mode], rounds)

            end.record()
            end.synchronize()

            us = (
                start.elapsed_time(end)
                * 1000
                / (rounds * len(matrices))
            )

            samples[mode].append(us)

    baseline = statistics.median(samples["gemm"])

    rows = []

    print("\n========== SMALL-M BENCHMARK ==========")

    for mode in MODES:
        median = statistics.median(samples[mode])

        row = {
            "mode": mode,
            "M": 4,
            "N": 896,
            "K": 4864,
            "median_us": median,
            "min_us": min(samples[mode]),
            "max_us": max(samples[mode]),
            "speedup": baseline / median,
        }

        rows.append(row)

        print(
            f"{mode:>8}: "
            f"{median:.3f} us, "
            f"speedup={baseline / median:.3f}x"
        )

    save_csv("micro_benchmark.csv", rows)


def make_dispatch(weights, mode):
    down_ids = {
        id(layer.down_weight)
        for layer in weights.layers
    }

    def dispatch(X, W, bias=None):
        # 只改变 Batch=4 Decode 的 Down Projection
        if (
            id(W) in down_ids
            and X.ndim == 3
            and X.shape[0] == 4
            and X.shape[1] == 1
            and bias is None
        ):
            return METHODS[mode](X, W)

        return linear(X, W, bias)

    return dispatch


@torch.inference_mode()
def test_model_correctness(model, input_ids):
    reference_logits = []
    reference_tokens = []

    logits, cache = model.prefill(input_ids)

    # 使用原始自研模型生成参考 Token
    for _ in range(8):
        token = logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )

        logits = model.decode(token, cache)

        reference_tokens.append(token)
        reference_logits.append(logits)

    del cache, logits

    for mode in MODES:
        max_rel = 0.0
        max_scaled = 0.0

        dispatch = make_dispatch(model.weights, mode)

        with patch.object(
            decoder_module,
            "linear",
            dispatch,
        ):
            logits, cache = model.prefill(input_ids)

            for i, token in enumerate(reference_tokens):
                logits = model.decode(token, cache)

                rel, scaled = compare(
                    logits,
                    reference_logits[i],
                )

                max_rel = max(max_rel, rel)
                max_scaled = max(max_scaled, scaled)

            assert cache.seq_len == input_ids.shape[1] + 8

        assert max_rel <= 0.05
        assert max_scaled <= 0.10

        print(
            f"PASS: Full model {mode}, "
            f"rel_l2={max_rel:.6f}, "
            f"scaled_max={max_scaled:.6f}"
        )

        del logits, cache


@torch.inference_mode()
def end_to_end(model, input_ids):
    samples = {mode: [] for mode in MODES}

    def prefill(ids):
        return model.prefill(ids)

    def decode(ids, cache):
        return model.decode(ids, cache), cache

    def measure(mode):
        with patch.object(
            decoder_module,
            "linear",
            make_dispatch(model.weights, mode),
        ):
            return run_once(
                prefill,
                decode,
                input_ids,
                128,
            )

    # 每种方案预热2次
    for mode in MODES:
        for _ in range(2):
            measure(mode)

    # 每种方案正式测试3次，交错执行
    for r in range(3):
        order = MODES[r:] + MODES[:r]

        for mode in order:
            metrics = measure(mode)

            samples[mode].append(metrics)

            print(
                f"Repeat {r + 1}, {mode}: "
                f"TTFT={metrics['ttft_ms']:.3f} ms, "
                f"TPOT={metrics['tpot_ms']:.3f} ms, "
                f"Total={metrics['total_ms']:.3f} ms"
            )

    baseline = statistics.median(
        r["total_ms"]
        for r in samples["gemm"]
    )

    baseline_tpot = statistics.median(
        r["tpot_ms"]
        for r in samples["gemm"]
    )

    raw = []
    summary = []

    print("\n========== END-TO-END ==========")

    for mode in MODES:
        for i, metrics in enumerate(samples[mode]):
            raw.append({
                "mode": mode,
                "repeat": i + 1,
                **metrics,
            })

        row = {"mode": mode}

        for key in samples[mode][0]:
            row[key] = statistics.median(
                r[key] for r in samples[mode]
            )

        row["total_speedup"] = (
            baseline / row["total_ms"]
        )

        row["tpot_speedup"] = (
            baseline_tpot / row["tpot_ms"]
        )

        summary.append(row)

        print(
            f"{mode:>8}: "
            f"TTFT={row['ttft_ms']:.3f} ms, "
            f"TPOT={row['tpot_ms']:.3f} ms, "
            f"Total={row['total_ms']:.3f} ms, "
            f"Throughput={row['throughput']:.3f} tok/s, "
            f"Speedup={row['total_speedup']:.3f}x"
        )

    save_csv("end_to_end_raw.csv", raw)
    save_csv("end_to_end_summary.csv", summary)


@torch.inference_mode()
def main():
    torch.manual_seed(2026)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("GPU:", torch.cuda.get_device_name(0))

    weights, tokenizer = load_model_weights()

    model = MiniLLM(
        weights,
        max_seq_len=8192,
    )

    micro_benchmark(weights)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(2030)

    input_ids = torch.randint(
        0,
        model.config.vocab_size,
        (4, 37),
        generator=generator,
        dtype=torch.long,
    ).cuda()

    test_model_correctness(model, input_ids)

    end_to_end(model, input_ids)

    print("\n" + "=" * 60)
    print("SMALL-M BENCHMARK ALL COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
