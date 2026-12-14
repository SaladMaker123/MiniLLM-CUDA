import torch
import transformers

from transformers import AutoModelForCausalLM

from minillm.model_weights import load_model_weights
from minillm.model import MiniLLM

from test_model_prefill import (
    MODEL_ID,
    DEVICE,
    DTYPE,
    MAX_SEQ_LEN,
    compare,
    compare_cache,
    expect_value_error,
)


def run_case(
    model,
    reference,
    input_ids,
    decode_steps,
    name,
):
    B, prompt_len = input_ids.shape

    # 1. 执行完整 Prefill
    logits, cache = model.prefill(input_ids)

    ref = reference(
        input_ids=input_ids,
        use_cache=True,
        logits_to_keep=1,
    )

    ref_cache = ref.past_key_values

    compare("Prefill logits", logits, ref.logits)

    compare_cache(
        model, cache, ref_cache, B, prompt_len
    )

    print(
        f"PASS: {name}, B={B}, "
        f"Prefill S={prompt_len}"
    )

    total_top1 = 0
    total_top5 = 0

    # 2. 连续执行完整 Decode
    for step in range(1, decode_steps + 1):

        # 两个模型使用完全相同的输入 Token
        next_token = ref.logits.argmax(
            dim=-1
        ).contiguous()

        old_len = cache.seq_len
        expected_len = old_len + 1

        # 保存旧 Cache，用于检查历史数据未被修改
        old_entries = [
            cache.get(i)
            for i in range(model.config.num_hidden_layers)
        ]

        # 自研模型 Decode
        logits = model.decode(
            next_token,
            cache,
        )

        # Hugging Face Decode
        ref = reference(
            input_ids=next_token,
            past_key_values=ref_cache,
            use_cache=True,
            logits_to_keep=1,
        )

        ref_cache = ref.past_key_values

        assert logits.shape == (
            B, 1, model.config.vocab_size
        )

        logits_error = compare(
            f"Decode {step} logits",
            logits,
            ref.logits,
        )

        k_error, v_error = compare_cache(
            model,
            cache,
            ref_cache,
            B,
            expected_len,
        )

        # 检查历史 KV 数据保持不变
        for i, (old_k, old_v) in enumerate(old_entries):
            K, V = cache.get(i)

            assert torch.equal(
                K[:, :, :old_len, :],
                old_k,
            )

            assert torch.equal(
                V[:, :, :old_len, :],
                old_v,
            )

        # Top-1 一致性
        actual_top1 = logits.argmax(dim=-1)
        expected_top1 = ref.logits.argmax(dim=-1)

        top1_match = (
            actual_top1 == expected_top1
        ).sum().item()

        # Top-5 重合率
        actual_top5 = logits[:, 0, :].topk(5).indices
        expected_top5 = ref.logits[:, 0, :].topk(5).indices

        top5_overlap = (
            actual_top5.unsqueeze(-1)
            == expected_top5.unsqueeze(-2)
        ).any(dim=-1).sum().item()

        total_top1 += top1_match
        total_top5 += top5_overlap

        print(
            f"PASS: {name}, B={B}, "
            f"Decode={step}, "
            f"cache_len={expected_len}, "
            f"logits_rel_l2={logits_error:.6f}, "
            f"K_rel_l2={k_error:.6f}, "
            f"V_rel_l2={v_error:.6f}, "
            f"top1={top1_match}/{B}, "
            f"top5={top5_overlap}/{B * 5}"
        )

    assert cache.seq_len == prompt_len + decode_steps

    print(
        f"SUMMARY: {name}, "
        f"top1={total_top1}/{B * decode_steps}, "
        f"top5={total_top5}/{B * decode_steps * 5}"
    )

    return cache


def test_invalid_inputs(model):
    token = torch.zeros(
        (1, 1),
        device=DEVICE,
        dtype=torch.long,
    )

    # 空 Cache
    empty_cache = model.create_cache(1)

    expect_value_error(
        lambda: model.decode(token, empty_cache)
    )

    # 正常 Prefill
    prompt = torch.zeros(
        (1, 17),
        device=DEVICE,
        dtype=torch.long,
    )

    logits, cache = model.prefill(prompt)

    old_len = cache.seq_len

    invalid_inputs = [
        # 一次输入多个 Token
        token.repeat(1, 2),

        # Batch Size 不匹配
        token.repeat(2, 1),

        # 错误的数据类型
        token.to(torch.float16),

        # 错误的设备
        token.cpu(),

        # 错误的维度
        token.reshape(-1),

        # 空输入
        token[:, :0],
    ]

    for invalid in invalid_inputs:
        expect_value_error(
            lambda: model.decode(invalid, cache)
        )

        assert cache.seq_len == old_len

    expect_value_error(
        lambda: model.decode(token, None)
    )

    # 验证非法输入后仍可正常 Decode
    logits = model.decode(token, cache)

    assert cache.seq_len == old_len + 1

    print("PASS: Invalid decode inputs")


@torch.inference_mode()
def main():
    torch.manual_seed(2026)

    assert transformers.__version__ == "4.57.6"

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

    cases = [
        # B, Prompt Length, Decode Steps
        (1, 1, 5),
        (1, 37, 8),
        (2, 17, 5),
        (4, 33, 5),
        (1, 257, 5),
        (1, MAX_SEQ_LEN - 1, 1),
    ]

    for B, S, steps in cases:
        input_ids = torch.randint(
            0,
            model.config.vocab_size,
            (B, S),
            device=DEVICE,
        )

        cache = run_case(
            model,
            reference,
            input_ids,
            steps,
            "Random input",
        )

        # 最大容量边界检查
        if cache.seq_len == MAX_SEQ_LEN:
            token = torch.zeros(
                (B, 1),
                device=DEVICE,
                dtype=torch.long,
            )

            expect_value_error(
                lambda: model.decode(token, cache)
            )

            assert cache.seq_len == MAX_SEQ_LEN

            print("PASS: Decode capacity limit")

        del cache

    # 真实文本连续 Decode
    prompts = [
        "What is CUDA?",
        "Explain how GPU memory works.",
        "The capital of France is",
    ]

    for i, prompt in enumerate(prompts):
        input_ids = tokenizer(
            prompt,
            return_tensors="pt",
        ).input_ids.to(DEVICE)

        run_case(
            model,
            reference,
            input_ids,
            16,
            f"Real prompt {i + 1}",
        )

    test_invalid_inputs(model)

    torch.cuda.synchronize()

    print("\n" + "=" * 50)
    print("MODEL DECODE ALL CHECKS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    main()
