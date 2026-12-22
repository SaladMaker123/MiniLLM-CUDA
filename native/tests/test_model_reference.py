import sys
import math

from pathlib import Path

import torch

from transformers import AutoModelForCausalLM

from minillm.model_weights import load_model_weights
from minillm.model import MiniLLM


root = Path(sys.argv[1])
model_dir = Path(sys.argv[2])

torch.backends.cuda.matmul.allow_tf32 = False


def read(name, shape, dtype):
    return torch.from_file(
        str(root / name),
        shared=False,
        size=math.prod(shape),
        dtype=dtype,
    ).reshape(shape).cuda()


def compare(actual, expected, name, limit):
    actual = actual.float()
    expected = expected.float()

    assert torch.isfinite(actual).all(), name
    assert torch.isfinite(expected).all(), name

    error = actual - expected

    relative_l2 = (
        torch.linalg.vector_norm(error) /
        torch.linalg.vector_norm(expected).clamp_min(1e-8)
    ).item()

    max_error = error.abs().max().item()
    max_ref = expected.abs().max().item()

    assert relative_l2 <= limit, (
        name, "relative_l2", relative_l2
    )

    assert max_error <= 0.1 + 3 * limit * max_ref, (
        name, "max_error", max_error
    )

    matches = (
        actual.argmax(dim=-1) ==
        expected.argmax(dim=-1)
    ).sum().item()

    return relative_l2, max_error, matches


with torch.inference_mode():

    weights, _ = load_model_weights(
        str(model_dir)
    )

    legacy = MiniLLM(
        weights,
        max_seq_len=512,
    )

    hf = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.float16,
        local_files_only=True,
        attn_implementation="sdpa",
    ).cuda().eval()

    vocab = weights.config.vocab_size

    legacy_cache = {}
    hf_cache = {}

    passed = 0

    for line in (
        root / "manifest.txt"
    ).read_text().splitlines():

        name, step, B, S = line.split()

        step, B, S = map(int, (step, B, S))

        prefix = f"{name}_{step}"

        ids = read(
            f"{prefix}_ids.bin",
            (B, S),
            torch.int64,
        )

        native = read(
            f"{prefix}_logits.bin",
            (B, 1, vocab),
            torch.float16,
        )

        # 原 MiniLLM-CUDA 参考路径
        if step == 0:
            old_logits, cache = legacy.prefill(ids)
            legacy_cache[name] = cache
        else:
            old_logits = legacy.decode(
                ids, legacy_cache[name]
            )

        # Hugging Face 参考路径
        result = hf(
            input_ids=ids,
            past_key_values=hf_cache.get(name),
            use_cache=True,
        )

        hf_cache[name] = result.past_key_values

        hf_logits = result.logits[:, -1:, :]

        r1, e1, m1 = compare(
            native,
            old_logits,
            prefix + "_legacy",
            0.01,
        )

        r2, e2, m2 = compare(
            native,
            hf_logits,
            prefix + "_hf",
            0.03,
        )

        print(
            f"[PASS] {prefix} "
            f"legacy_rel_l2={r1:.8f} "
            f"legacy_max_error={e1:.8f} "
            f"legacy_top1={m1}/{B} "
            f"hf_rel_l2={r2:.8f} "
            f"hf_max_error={e2:.8f} "
            f"hf_top1={m2}/{B}",
            flush=True,
        )

        passed += 1

    assert passed == 15

    print(
        f"[PASS] All real model comparisons: {passed} cases"
    )
