from collections import defaultdict
from contextlib import contextmanager, ExitStack
from pathlib import Path

import torch

import profile_end_to_end as base


RESULT_DIR = Path(
    "results/task012/profile/cuda_events"
)

DECODE_STEPS = 3


@torch.inference_mode()
def measure(model, input_ids, phase):
    B, S = input_ids.shape
    records = []

    @contextmanager
    def timed_region(name):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        try:
            yield
        finally:
            end.record()
            records.append((name, start, end))

    if phase == "decode":
        logits, cache = model.prefill(input_ids)
        token = base.select_token(logits)

    torch.cuda.synchronize()

    phase_start = torch.cuda.Event(enable_timing=True)
    phase_end = torch.cuda.Event(enable_timing=True)

    steps = 1 if phase == "prefill" else DECODE_STEPS

    original_record = base.record_function
    base.record_function = timed_region

    try:
        with ExitStack() as stack:
            base.install_tags(stack, model.weights)

            phase_start.record()

            if phase == "prefill":
                logits, cache = model.prefill(input_ids)
                token = base.select_token(logits)
            else:
                for _ in range(DECODE_STEPS):
                    logits = model.decode(token, cache)
                    token = base.select_token(logits)

            phase_end.record()
            torch.cuda.synchronize()

    finally:
        base.record_function = original_record

    durations = defaultdict(float)
    counts = defaultdict(int)

    for name, start, end in records:
        name = name.replace("MINILLM::", "", 1)

        durations[name] += start.elapsed_time(end) * 1000
        counts[name] += 1

    total_us = phase_start.elapsed_time(phase_end) * 1000
    classified_us = sum(durations.values())

    assert total_us > 0
    assert classified_us > 0

    rows = []

    for name in durations:
        rows.append({
            "batch": B,
            "prompt_len": S,
            "phase": phase,
            "module": name,
            "calls_per_step": counts[name] / steps,
            "event_us_per_step": durations[name] / steps,
            "phase_share_pct":
                durations[name] / total_us * 100,
            "classified_share_pct":
                durations[name] / classified_us * 100,
            "phase_us_per_step": total_us / steps,
        })

    rows.sort(
        key=lambda r: r["event_us_per_step"],
        reverse=True,
    )

    print("\n" + "=" * 70)
    print(f"B={B}, S={S}, Phase={phase}")
    print(f"Phase elapsed: {total_us / steps:.3f} us/step")
    print("-" * 70)

    for row in rows:
        print(
            f"{row['module']:<28}"
            f"{row['event_us_per_step']:>12.3f} us"
            f"{row['phase_share_pct']:>10.2f}%"
        )

    print(
        f"Unclassified elapsed: "
        f"{(total_us - classified_us) / steps:.3f} us/step"
    )

    base.save_csv(
        RESULT_DIR / f"b{B}_s{S}_{phase}_modules.csv",
        rows,
    )

    return rows


@torch.inference_mode()
def main():
    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("GPU:", torch.cuda.get_device_name(0))
    print("Timing method: CUDA Event")

    weights, tokenizer = base.load_model_weights()

    model = base.MiniLLM(
        weights,
        max_seq_len=8192,
    )

    all_rows = []

    for B, S, seed in base.CASES:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)

        input_ids = torch.randint(
            0,
            model.config.vocab_size,
            (B, S),
            generator=generator,
            dtype=torch.long,
        ).cuda()

        # 预热
        for _ in range(2):
            logits, cache = model.prefill(input_ids)

            for _ in range(DECODE_STEPS):
                token = base.select_token(logits)
                logits = model.decode(token, cache)

            del logits, cache, token

        torch.cuda.synchronize()

        all_rows.extend(
            measure(model, input_ids, "prefill")
        )

        all_rows.extend(
            measure(model, input_ids, "decode")
        )

    base.save_csv(
        RESULT_DIR / "all_modules.csv",
        all_rows,
    )

    print("\n" + "=" * 70)
    print("CUDA EVENT PROFILING ALL COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
