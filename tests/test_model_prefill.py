import torch
import transformers

from transformers import AutoModelForCausalLM

from minillm.model_weights import load_model_weights
from minillm.model import MiniLLM


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda"
DTYPE = torch.float16
MAX_SEQ_LEN = 512

REL_L2_LIMIT = 0.05
SCALED_MAX_LIMIT = 0.10


def compare(name, actual, expected):
    assert actual.shape == expected.shape, name
    assert actual.dtype == expected.dtype, name

    actual = actual.float()
    expected = expected.float()

    assert torch.isfinite(actual).all().item(), name
    assert torch.isfinite(expected).all().item(), name

    diff = actual - expected

    max_abs = diff.abs().max().item()

    rel_l2 = (
        diff.norm()
        / expected.norm().clamp_min(1e-8)
    ).item()

    scaled_max = (
        diff.abs().max()
        / expected.abs().max().clamp_min(1e-8)
    ).item()

    assert rel_l2 <= REL_L2_LIMIT, (
        f"{name}: rel_l2={rel_l2:.6f}, "
        f"max_abs={max_abs:.6f}"
    )

    assert scaled_max <= SCALED_MAX_LIMIT, (
        f"{name}: scaled_max={scaled_max:.6f}, "
        f"max_abs={max_abs:.6f}"
    )

    return rel_l2


def compare_cache(model, cache, ref_cache, B, S):
    config = model.config

    assert cache.seq_len == S

    expected_bytes = (
        2
        * config.num_hidden_layers
        * B
        * config.num_key_value_heads
        * S
        * config.head_dim
        * 2
    )

    assert cache.memory_bytes == expected_bytes

    max_k_error = 0.0
    max_v_error = 0.0

    for i in range(config.num_hidden_layers):
        K, V = cache.get(i)
        ref_k, ref_v = ref_cache[i]

        expected_shape = (
            B,
            config.num_key_value_heads,
            S,
            config.head_dim,
        )

        assert K.shape == expected_shape
        assert V.shape == expected_shape

        assert K.is_contiguous()
        assert V.is_contiguous()

        assert cache.layer_length(i) == S

        k_error = compare(
            f"Layer {i} K cache", K, ref_k
        )

        v_error = compare(
            f"Layer {i} V cache", V, ref_v
        )

        max_k_error = max(max_k_error, k_error)
        max_v_error = max(max_v_error, v_error)

    return max_k_error, max_v_error


def run_case(model, reference, input_ids, name):
    B, S = input_ids.shape

    logits, cache = model.prefill(input_ids)

    ref = reference(
        input_ids=input_ids,
        use_cache=True,
        logits_to_keep=1,
    )

    assert logits.shape == (
        B, 1, model.config.vocab_size
    )

    logits_error = compare(
        f"{name} logits",
        logits,
        ref.logits,
    )

    k_error, v_error = compare_cache(
        model,
        cache,
        ref.past_key_values,
        B,
        S,
    )

    actual_top1 = logits.argmax(dim=-1)
    expected_top1 = ref.logits.argmax(dim=-1)

    top1_match = (
        actual_top1 == expected_top1
    ).sum().item()

    actual_top5 = logits[:, 0, :].topk(5).indices
    expected_top5 = ref.logits[:, 0, :].topk(5).indices

    top5_overlap = (
        actual_top5.unsqueeze(-1)
        == expected_top5.unsqueeze(-2)
    ).any(dim=-1).sum().item()

    print(
        f"PASS: {name}, B={B}, S={S}, "
        f"logits_rel_l2={logits_error:.6f}, "
        f"K_rel_l2={k_error:.6f}, "
        f"V_rel_l2={v_error:.6f}, "
        f"top1_match={top1_match}/{B}, "
        f"top5_overlap={top5_overlap}/{B * 5}"
    )


def test_all_logits(model, reference, input_ids):
    B, S = input_ids.shape

    logits, cache = model.prefill(
        input_ids,
        return_all_logits=True,
    )

    ref = reference(
        input_ids=input_ids,
        use_cache=True,
        logits_to_keep=0,
    )

    assert logits.shape == (
        B, S, model.config.vocab_size
    )

    error = compare(
        "All sequence logits",
        logits,
        ref.logits,
    )

    # 检查每个 Token，避免整体误差掩盖局部异常
    diff = logits.float() - ref.logits.float()

    token_errors = (
        diff.norm(dim=-1)
        / ref.logits.float().norm(dim=-1).clamp_min(1e-8)
    )

    max_token_error = token_errors.max().item()

    assert max_token_error <= REL_L2_LIMIT, (
        f"Max token error: {max_token_error:.6f}"
    )

    compare_cache(
        model, cache, ref.past_key_values, B, S
    )

    last_logits, last_cache = model.prefill(input_ids)

    last_error = compare(
        "Last-token mode consistency",
        last_logits,
        logits[:, -1:, :],
    )

    assert last_cache.seq_len == cache.seq_len

    print(
        f"PASS: All sequence logits, "
        f"B={B}, S={S}, "
        f"rel_l2={error:.6f}, "
        f"max_token_rel_l2={max_token_error:.6f}, "
        f"last_token_rel_l2={last_error:.6f}"
    )


def expect_value_error(fn):
    try:
        fn()
    except ValueError:
        return

    raise AssertionError("Expected ValueError")


def test_invalid_inputs(model):
    invalid_inputs = [
        torch.zeros(
            (37,), device=DEVICE, dtype=torch.long
        ),
        torch.zeros(
            (1, 0), device=DEVICE, dtype=torch.long
        ),
        torch.zeros(
            (0, 37), device=DEVICE, dtype=torch.long
        ),
        torch.zeros(
            (1, 37), device=DEVICE, dtype=torch.float16
        ),
        torch.zeros(
            (1, 37), device="cpu", dtype=torch.long
        ),
        torch.zeros(
            (1, MAX_SEQ_LEN + 1),
            device=DEVICE,
            dtype=torch.long,
        ),
    ]

    for input_ids in invalid_inputs:
        expect_value_error(
            lambda: model.prefill(input_ids)
        )

    print("PASS: Invalid prefill inputs")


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

    assert all(
        t == "full_attention"
        for t in reference.config.layer_types
    )

    print("PASS: Hugging Face reference model loaded")

    cases = [
        (1, 1),
        (1, 37),
        (2, 17),
        (4, 1),
        (4, 33),
        (1, 257),
        (1, 512),
    ]

    for B, S in cases:
        input_ids = torch.randint(
            0,
            model.config.vocab_size,
            (B, S),
            device=DEVICE,
        )

        run_case(
            model,
            reference,
            input_ids,
            "Random input",
        )

    # 真实文本输入
    prompts = [
        "What is CUDA?",
        "Explain how a GPU executes parallel programs.",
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
            f"Real prompt {i + 1}",
        )

    # 完整序列 Logits 检查
    input_ids = torch.randint(
        0,
        model.config.vocab_size,
        (2, 17),
        device=DEVICE,
    )

    test_all_logits(
        model,
        reference,
        input_ids,
    )

    test_invalid_inputs(model)

    torch.cuda.synchronize()

    print("\n" + "=" * 50)
    print("MODEL PREFILL ALL CHECKS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    main()
