import json
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer


binary = sys.argv[1]
model_dir = sys.argv[2]

tokenizer = AutoTokenizer.from_pretrained(
    model_dir,
    local_files_only=True,
    use_fast=True,
)

generation_config = json.loads(
    (Path(model_dir) / "generation_config.json").read_text()
)

eos_ids = generation_config["eos_token_id"]

if isinstance(eos_ids, int):
    eos_ids = [eos_ids]


def invoke(args):
    result = subprocess.run(
        [
            binary,
            "--model-dir", model_dir,
            *args,
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"CLI failed:\n{result.stdout}\n{result.stderr}"
        )

    return result.stdout


def check_case(
    name,
    prompt,
    max_new_tokens,
    raw=False,
    ignore_eos=False,
    system=None,
    exact_capacity=False,
):
    args = [
        "--prompt", prompt,
        "--max-new-tokens", str(max_new_tokens),
        "--json",
    ]

    if raw:
        args.append("--raw")
        formatted = prompt
    else:
        messages = []

        if system is not None:
            messages.append({
                "role": "system",
                "content": system,
            })

            args.extend(["--system", system])

        messages.append({
            "role": "user",
            "content": prompt,
        })

        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    expected_ids = tokenizer.encode(
        formatted,
        add_special_tokens=False,
    )

    required_capacity = (
        len(expected_ids)
        + max(0, max_new_tokens - 1)
    )

    if exact_capacity:
        args.extend([
            "--max-seq-len",
            str(required_capacity),
        ])

    if ignore_eos:
        args.append("--ignore-eos")

    result = json.loads(invoke(args))

    assert result["input_ids"] == expected_ids, name

    output_ids = result["output_ids"]

    assert result["prompt_tokens"] == len(expected_ids)
    assert result["generated_tokens"] == len(output_ids)
    assert result["cache_capacity"] == required_capacity

    assert all(
        0 <= token < len(tokenizer)
        for token in output_ids
    )

    assert len(output_ids) <= max_new_tokens

    if ignore_eos:
        assert len(output_ids) == max_new_tokens

    elif len(output_ids) < max_new_tokens:
        assert output_ids
        assert output_ids[-1] in eos_ids

    if output_ids:
        assert result["cache_length"] == (
            len(expected_ids)
            + len(output_ids)
            - 1
        )

    expected_text = tokenizer.decode(
        output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    assert result["text"] == expected_text, name

    print(
        f"[PASS] {name}: "
        f"prompt={len(expected_ids)} "
        f"generated={len(output_ids)} "
        f"capacity={result['cache_capacity']}"
    )

    print(f"       Output: {result['text']!r}")


def reject(name, args):
    result = subprocess.run(
        [
            binary,
            "--model-dir", model_dir,
            *args,
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0, name

    print(f"[PASS] Reject {name}")


check_case(
    "Raw English",
    "The capital of China is",
    8,
    raw=True,
    ignore_eos=True,
)

check_case(
    "Chinese chat",
    "请介绍一下CUDA。",
    12,
)

check_case(
    "Custom system prompt",
    "What is a GPU?",
    8,
    system="Answer briefly.",
)

check_case(
    "Exact cache capacity",
    "Hello world",
    4,
    raw=True,
    ignore_eos=True,
    exact_capacity=True,
)

check_case(
    "Zero generated tokens",
    "Hello",
    0,
    raw=True,
)

reject(
    "missing prompt",
    [],
)

reject(
    "negative max new tokens",
    [
        "--prompt", "Hello",
        "--max-new-tokens", "-1",
    ],
)

reject(
    "insufficient cache capacity",
    [
        "--prompt", "Hello world",
        "--max-new-tokens", "8",
        "--max-seq-len", "1",
    ],
)

reject(
    "excessive generation length",
    [
        "--prompt", "Hello",
        "--max-new-tokens", "100000",
    ],
)

reject(
    "system prompt with raw mode",
    [
        "--prompt", "Hello",
        "--raw",
        "--system", "Answer briefly.",
    ],
)

reject(
    "unknown option",
    [
        "--prompt", "Hello",
        "--unknown",
    ],
)

print("[PASS] All native CLI reference checks passed")
