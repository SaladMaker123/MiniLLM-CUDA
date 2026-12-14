import torch

from types import SimpleNamespace
from transformers import AutoModelForCausalLM

from minillm.model_weights import load_model_weights
from minillm.model import MiniLLM
from minillm.generation import generate

from test_model_prefill import (
    MODEL_ID,
    DEVICE,
    DTYPE,
    compare,
    expect_value_error,
)


MAX_SEQ_LEN = 512


@torch.inference_mode()
def reference_generate(reference, input_ids, steps):
    generated = []
    scores = []

    output = reference(
        input_ids=input_ids,
        use_cache=True,
        logits_to_keep=1,
    )

    for step in range(steps):
        logits = output.logits

        next_token = logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )

        generated.append(next_token)
        scores.append(logits)

        if step + 1 == steps:
            break

        output = reference(
            input_ids=next_token,
            past_key_values=output.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )

    return torch.cat(generated, dim=1), scores


def check_first_difference(
    model,
    input_ids,
    actual,
    expected,
    ref_scores,
):
    B = input_ids.shape[0]

    for b in range(B):
        mismatch = torch.nonzero(
            actual[b] != expected[b]
        ).flatten()

        if mismatch.numel() == 0:
            continue

        pos = mismatch[0].item()

        # 使用相同历史 Token 重现首次生成分歧
        logits, cache = model.prefill(input_ids)

        for step in range(pos):
            logits = model.decode(
                actual[:, step:step + 1].contiguous(),
                cache,
            )

        actual_id = actual[b, pos].item()
        expected_id = expected[b, pos].item()

        a = logits[b:b + 1]
        r = ref_scores[pos][b:b + 1]

        assert a.argmax(dim=-1).item() == actual_id

        error = compare(
            "First divergent token logits",
            a,
            r,
        )

        r = r.float().reshape(-1)
        a = a.float().reshape(-1)

        gap = (
            r[expected_id] - r[actual_id]
        ).item()

        max_error = (a - r).abs().max().item()

        print(
            f"FIRST DIFFERENCE: batch={b}, "
            f"step={pos + 1}, "
            f"actual_id={actual_id}, "
            f"expected_id={expected_id}, "
            f"logits_rel_l2={error:.6f}, "
            f"reference_gap={gap:.6f}, "
            f"max_abs_error={max_error:.6f}"
        )


def run_case(
    model,
    reference,
    tokenizer,
    input_ids,
    steps,
    name,
    show_text=False,
):
    actual = generate(
        model,
        input_ids,
        max_new_tokens=steps,
    )

    expected, ref_scores = reference_generate(
        reference,
        input_ids,
        steps,
    )

    B = input_ids.shape[0]

    assert actual.shape == (B, steps)
    assert actual.dtype == torch.long
    assert actual.device == input_ids.device

    assert (actual >= 0).all().item()
    assert (
        actual < model.config.vocab_size
    ).all().item()

    matches = (
        actual == expected
    ).sum().item()

    total = actual.numel()

    if matches != total:
        check_first_difference(
            model,
            input_ids,
            actual,
            expected,
            ref_scores,
        )

    print(
        f"PASS: {name}, "
        f"B={B}, "
        f"prompt_len={input_ids.shape[1]}, "
        f"generated={steps}, "
        f"token_match={matches}/{total}, "
        f"match_rate={100 * matches / total:.2f}%"
    )

    if show_text:
        print("\n========== MiniLLM ==========")
        print(tokenizer.decode(
            actual[0].tolist(),
            skip_special_tokens=True,
        ))

        print("\n======== Hugging Face ========")
        print(tokenizer.decode(
            expected[0].tolist(),
            skip_special_tokens=True,
        ))
        print("==============================\n")


def test_generation_loop(model, input_ids):
    # 独立检查生成循环是否正确
    actual = generate(
        model,
        input_ids,
        max_new_tokens=8,
    )

    logits, cache = model.prefill(input_ids)

    tokens = []

    for i in range(8):
        token = logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )

        tokens.append(token)

        if i < 7:
            logits = model.decode(token, cache)

    expected = torch.cat(tokens, dim=1)

    assert torch.equal(actual, expected)

    assert cache.seq_len == input_ids.shape[1] + 7

    print("PASS: Generation loop consistency")


def test_eos(model, input_ids):
    first = generate(
        model,
        input_ids,
        max_new_tokens=1,
    )

    eos_id = first[0, 0].item()

    actual = generate(
        model,
        input_ids,
        max_new_tokens=32,
        eos_token_ids=eos_id,
    )

    assert actual.shape == (1, 1)
    assert torch.equal(actual, first)

    print("PASS: EOS early stopping")


def test_batch_eos():

    # 模拟两个 Batch 样本在不同时间结束
    class FakeModel:
        config = SimpleNamespace(vocab_size=8)
        max_seq_len = 32

        def __init__(self):
            self.prefill_calls = 0
            self.decode_calls = 0

        def _validate_input(self, input_ids):
            assert input_ids.shape == (2, 3)

        def make_logits(self, tokens):
            logits = torch.full(
                (2, 1, 8),
                -100.0,
            )

            for b, token in enumerate(tokens):
                logits[b, 0, token] = 100.0

            return logits

        def prefill(self, input_ids):
            self.prefill_calls += 1
            return self.make_logits([2, 3]), None

        def decode(self, input_ids, cache):
            self.decode_calls += 1

            assert input_ids.tolist() == [[2], [3]]

            return self.make_logits([5, 2])

    model = FakeModel()

    actual = generate(
        model,
        torch.zeros((2, 3), dtype=torch.long),
        max_new_tokens=8,
        eos_token_ids=[2, 7],
        pad_token_id=0,
    )

    assert actual.tolist() == [
        [2, 0],
        [3, 2],
    ]

    assert model.prefill_calls == 1
    assert model.decode_calls == 1

    print("PASS: Batch EOS and padding")


def test_invalid_inputs(model, input_ids):
    empty = generate(
        model,
        input_ids,
        max_new_tokens=0,
    )

    assert empty.shape == (input_ids.shape[0], 0)

    expect_value_error(
        lambda: generate(
            model,
            input_ids,
            max_new_tokens=-1,
        )
    )

    expect_value_error(
        lambda: generate(
            model,
            input_ids,
            max_new_tokens=MAX_SEQ_LEN + 1,
        )
    )

    expect_value_error(
        lambda: generate(
            model,
            input_ids,
            eos_token_ids=[-1],
        )
    )

    expect_value_error(
        lambda: generate(
            model,
            input_ids,
            pad_token_id=-1,
        )
    )

    # Cache 容量边界：最后一个 Token 无须写入 Cache
    small_model = MiniLLM(
        model.weights,
        max_seq_len=input_ids.shape[1] + 1,
    )

    result = generate(
        small_model,
        input_ids,
        max_new_tokens=2,
    )

    assert result.shape == (input_ids.shape[0], 2)

    expect_value_error(
        lambda: generate(
            small_model,
            input_ids,
            max_new_tokens=3,
        )
    )

    print("PASS: Invalid inputs and capacity checks")


def encode_prompt(tokenizer, prompt):
    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    return tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids.to(DEVICE)


@torch.inference_mode()
def main():
    torch.manual_seed(2026)

    weights, tokenizer = load_model_weights()

    model = MiniLLM(
        weights,
        max_seq_len=MAX_SEQ_LEN,
    )

    reference = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=DTYPE,
        attn_implementation="eager",
    ).to(DEVICE).eval()

    print("PASS: Reference model loaded")

    # 真实文本生成
    prompts = [
        ("What is CUDA?", 128),
        ("Explain GPU memory in simple terms.", 32),
        ("What is the capital of France?", 16),
    ]

    for i, (prompt, steps) in enumerate(prompts):
        input_ids = encode_prompt(
            tokenizer,
            prompt,
        )

        run_case(
            model,
            reference,
            tokenizer,
            input_ids,
            steps,
            f"Real prompt {i + 1}",
            show_text=True,
        )

    # Batch 生成
    for B in [1, 2, 4]:
        input_ids = torch.randint(
            0,
            model.config.vocab_size,
            (B, 37),
            device=DEVICE,
        )

        run_case(
            model,
            reference,
            tokenizer,
            input_ids,
            8,
            "Random input",
        )

    input_ids = encode_prompt(
        tokenizer,
        "What is CUDA?",
    )

    test_generation_loop(model, input_ids)
    test_eos(model, input_ids)
    test_batch_eos()
    test_invalid_inputs(model, input_ids)

    torch.cuda.synchronize()

    print("\n" + "=" * 50)
    print("MODEL GENERATION ALL CHECKS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    main()
