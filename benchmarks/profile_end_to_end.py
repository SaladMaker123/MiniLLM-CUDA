import csv
import importlib
from pathlib import Path
from functools import wraps
from contextlib import ExitStack
from unittest.mock import patch

import torch

from torch.profiler import (
    profile,
    ProfilerActivity,
    record_function,
)

from minillm.model_weights import load_model_weights
from minillm.model import MiniLLM
from minillm.kv_cache import KVCache


RESULT_DIR = Path("results/task012/profile")

CASES = [
    # Batch, Prompt Length, Random Seed
    (1, 37, 2026),
    (1, 4096, 2029),
    (4, 37, 2030),
]

DECODE_STEPS = 3

decoder_module = importlib.import_module(
    "minillm.decoder_layer"
)

model_module = importlib.import_module(
    "minillm.model"
)


def tagged(fn, name):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        with record_function("MINILLM::" + name):
            return fn(*args, **kwargs)

    return wrapper


def build_weight_names(weights):
    names = {}

    fields = [
        ("q_weight", "Q Projection"),
        ("k_weight", "K Projection"),
        ("v_weight", "V Projection"),
        ("o_weight", "O Projection"),
        ("gate_weight", "Gate Projection"),
        ("up_weight", "Up Projection"),
        ("down_weight", "Down Projection"),
    ]

    for layer in weights.layers:
        for field, name in fields:
            names[id(getattr(layer, field))] = name

    names[id(weights.lm_head)] = "LM Head"

    return names


def tagged_linear(fn, weight_names):
    @wraps(fn)
    def wrapper(X, W, *args, **kwargs):
        name = weight_names.get(
            id(W), "Other Linear"
        )

        M = X.shape[0] * X.shape[1]

        operator = "GEMV" if M == 1 else "GEMM"

        label = f"{name} ({operator})"

        with record_function("MINILLM::" + label):
            return fn(X, W, *args, **kwargs)

    return wrapper


def install_tags(stack, weights):
    weight_names = build_weight_names(weights)

    for module in [decoder_module, model_module]:
        stack.enter_context(
            patch.object(
                module,
                "linear",
                tagged_linear(
                    module.linear,
                    weight_names,
                ),
            )
        )

    functions = [
        ("rms_norm", "RMSNorm"),
        ("swi_glu", "SwiGLU"),
        ("apply_rope", "RoPE and Layout"),
        ("attention", "Attention"),
        ("merge_heads", "Merge Heads"),
    ]

    for field, name in functions:
        stack.enter_context(
            patch.object(
                decoder_module,
                field,
                tagged(
                    getattr(decoder_module, field),
                    name,
                ),
            )
        )

    stack.enter_context(
        patch.object(
            model_module,
            "rms_norm",
            tagged(
                model_module.rms_norm,
                "Final RMSNorm",
            ),
        )
    )

    stack.enter_context(
        patch.object(
            KVCache,
            "update",
            tagged(
                KVCache.update,
                "KV Cache Update",
            ),
        )
    )

    stack.enter_context(
        patch.object(
            model_module.F,
            "embedding",
            tagged(
                model_module.F.embedding,
                "Embedding",
            ),
        )
    )


def select_token(logits):
    with record_function("MINILLM::Argmax"):
        return logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def save_profile(prof, B, S, phase, steps):
    prefix = f"b{B}_s{S}_{phase}"

    averages = prof.key_averages()

    # 统计所有 GPU 活动的累计时间
    gpu_events = [
        event
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]

    total_gpu_us = sum(
        event.time_range.elapsed_us()
        for event in gpu_events
    )

    print("CUDA event count:", len(gpu_events))
    print("Total CUDA duration:", total_gpu_us)

    if total_gpu_us <= 0:
        raise RuntimeError(
            "Profiler did not collect CUDA activities"
        )

    rows = []

    for event in averages:
        if not event.key.startswith("MINILLM::"):
            continue

        gpu_us = event.device_time_total

        rows.append({
            "batch": B,
            "prompt_len": S,
            "phase": phase,
            "module": event.key.replace(
                "MINILLM::", "", 1
            ),
            "calls_per_step": event.count / steps,
            "gpu_us_per_step": gpu_us / steps,
            "gpu_share_pct":
                100 * gpu_us / total_gpu_us,
            "cpu_us_per_step":
                event.cpu_time_total / steps,
        })

    rows.sort(
        key=lambda row: row["gpu_us_per_step"],
        reverse=True,
    )

    classified_gpu_us = sum(
        row["gpu_us_per_step"] for row in rows
    )

    unclassified_gpu_us = (
        total_gpu_us / steps - classified_gpu_us
    )

    save_csv(
        RESULT_DIR / f"{prefix}_modules.csv",
        rows,
    )

    # 保存原始算子及 Kernel 统计
    with (
        RESULT_DIR / f"{prefix}_operators.txt"
    ).open("w") as f:
        f.write(
            averages.table(
                sort_by="self_device_time_total",
                row_limit=100,
            )
        )

    # 保存 GPU Kernel 活动排名
    kernels = {}

    for event in gpu_events:
        name = event.name

        if name not in kernels:
            kernels[name] = [0, 0.0]

        kernels[name][0] += 1
        kernels[name][1] += event.time_range.elapsed_us()

    kernel_rows = []

    for name, (count, duration) in kernels.items():
        kernel_rows.append({
            "kernel": name,
            "calls_per_step": count / steps,
            "gpu_us_per_step": duration / steps,
            "gpu_share_pct":
                100 * duration / total_gpu_us,
        })

    kernel_rows.sort(
        key=lambda row: row["gpu_us_per_step"],
        reverse=True,
    )

    save_csv(
        RESULT_DIR / f"{prefix}_kernels.csv",
        kernel_rows,
    )

    print("\n" + "=" * 80)
    print(f"B={B}, S={S}, Phase={phase}")
    print(
        f"Total GPU activity: "
        f"{total_gpu_us / steps:.3f} us/step"
    )

    print("-" * 80)

    for row in rows:
        print(
            f"{row['module']:<28}"
            f"{row['gpu_us_per_step']:>12.3f} us"
            f"{row['gpu_share_pct']:>10.2f}%"
        )

    print("-" * 80)

    print(
        f"Unclassified GPU activity: "
        f"{unclassified_gpu_us:.3f} us/step"
    )

    return rows


@torch.inference_mode()
def run_case(model, B, S, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    input_ids = torch.randint(
        0,
        model.config.vocab_size,
        (B, S),
        generator=generator,
        dtype=torch.long,
    ).cuda()

    # Warmup
    for _ in range(2):
        logits, cache = model.prefill(input_ids)

        for _ in range(DECODE_STEPS):
            token = select_token(logits)
            logits = model.decode(token, cache)

        del logits, cache, token

    torch.cuda.synchronize()

    activities = [
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA,
    ]

    # Prefill 性能分析
    with profile(
        activities=activities,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        logits, cache = model.prefill(input_ids)
        token = select_token(logits)

        torch.cuda.synchronize()

    rows = save_profile(
        prof, B, S, "prefill", 1
    )

    del prof

    # Decode 性能分析
    with profile(
        activities=activities,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for _ in range(DECODE_STEPS):
            logits = model.decode(token, cache)
            token = select_token(logits)

        torch.cuda.synchronize()

    rows.extend(
        save_profile(
            prof, B, S, "decode", DECODE_STEPS
        )
    )

    del prof, logits, cache, token

    return rows


def main():
    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    weights, tokenizer = load_model_weights()

    model = MiniLLM(
        weights,
        max_seq_len=8192,
    )

    all_rows = []

    with ExitStack() as stack:
        install_tags(stack, weights)

        for B, S, seed in CASES:
            all_rows.extend(
                run_case(model, B, S, seed)
            )

    save_csv(
        RESULT_DIR / "all_modules.csv",
        all_rows,
    )

    print("\n" + "=" * 80)
    print("END-TO-END PROFILING ALL COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
