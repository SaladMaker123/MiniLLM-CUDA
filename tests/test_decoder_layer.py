import inspect
import torch
import transformers

from transformers import Qwen2Config
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2RotaryEmbedding,
)

from minillm.model_weights import load_model_weights
from minillm.model_ops import build_rope_cache
from minillm.kv_cache import KVCache
from minillm.decoder_layer import decoder_layer


DEVICE = "cuda"
DTYPE = torch.float16
MAX_SEQ_LEN = 512

REL_L2_LIMIT = 0.02
SCALED_MAX_LIMIT = 0.05


def compare(name, actual, expected):
    assert actual.shape == expected.shape, name
    assert actual.dtype == expected.dtype, name
    assert torch.isfinite(actual).all().item(), name
    assert torch.isfinite(expected).all().item(), name

    actual = actual.float()
    expected = expected.float()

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


def build_hf_config(config):
    hf_config = Qwen2Config(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        rms_norm_eps=config.rms_norm_eps,
        rope_theta=config.rope_theta,
        max_position_embeddings=config.max_position_embeddings,
        hidden_act="silu",
        attention_dropout=0.0,
        use_sliding_window=False,
    )

    hf_config._attn_implementation = "eager"

    return hf_config


def build_reference_layer(hf_config, layer_idx, w):
    ref = Qwen2DecoderLayer(
        hf_config, layer_idx
    ).to(device=DEVICE, dtype=DTYPE).eval()

    state_dict = {
        "input_layernorm.weight": w.input_layernorm,
        "self_attn.q_proj.weight": w.q_weight,
        "self_attn.q_proj.bias": w.q_bias,
        "self_attn.k_proj.weight": w.k_weight,
        "self_attn.k_proj.bias": w.k_bias,
        "self_attn.v_proj.weight": w.v_weight,
        "self_attn.v_proj.bias": w.v_bias,
        "self_attn.o_proj.weight": w.o_weight,
        "post_attention_layernorm.weight":
            w.post_attention_layernorm,
        "mlp.gate_proj.weight": w.gate_weight,
        "mlp.up_proj.weight": w.up_weight,
        "mlp.down_proj.weight": w.down_weight,
    }

    ref.load_state_dict(state_dict, strict=True)

    return ref


def create_cache(config, B):
    return KVCache(
        num_layers=config.num_hidden_layers,
        batch_size=B,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        max_seq_len=MAX_SEQ_LEN,
        device=DEVICE,
        dtype=DTYPE,
    )


def reference_forward(
    ref_layer,
    hidden_states,
    hf_cache,
    rotary,
    start_pos,
):
    B, S, H = hidden_states.shape

    positions = torch.arange(
        start_pos,
        start_pos + S,
        device=DEVICE,
    )

    position_ids = positions.unsqueeze(0)

    cos, sin = rotary(hidden_states, position_ids)

    key_positions = torch.arange(
        start_pos + S,
        device=DEVICE,
    )

    blocked = (
        key_positions[None, :]
        > positions[:, None]
    )

    mask = torch.zeros(
        (1, 1, S, start_pos + S),
        device=DEVICE,
        dtype=DTYPE,
    )

    mask.masked_fill_(blocked, float("-inf"))

    return ref_layer(
        hidden_states=hidden_states,
        attention_mask=mask,
        position_ids=position_ids,
        past_key_values=hf_cache,
        use_cache=True,
        cache_position=positions,
        position_embeddings=(cos, sin),
    )


def run_case(
    weights,
    hf_config,
    reference_layers,
    rotary,
    rope_cos,
    rope_sin,
    B,
    prompt_len,
    decode_steps,
):
    config = weights.config

    cache = create_cache(config, B)
    hf_cache = DynamicCache(config=hf_config)

    start_pos = 0

    for step in range(decode_steps + 1):
        is_prefill = step == 0
        S = prompt_len if is_prefill else 1

        ids = torch.randint(
            0,
            config.vocab_size,
            (B, S),
            device=DEVICE,
        )

        X = weights.embed_tokens[ids].contiguous()

        max_output_error = 0.0
        max_k_error = 0.0
        max_v_error = 0.0

        for layer_idx in range(config.num_hidden_layers):
            prefix = f"B={B}, step={step}, layer={layer_idx}"

            actual = decoder_layer(
                X,
                weights.layers[layer_idx],
                config,
                cache,
                layer_idx,
                rope_cos,
                rope_sin,
                is_prefill=is_prefill,
            )

            expected = reference_forward(
                reference_layers[layer_idx],
                X,
                hf_cache,
                rotary,
                start_pos,
            )

            output_error = compare(
                f"{prefix} output",
                actual,
                expected,
            )

            actual_k, actual_v = cache.get(layer_idx)
            expected_k, expected_v = hf_cache[layer_idx]

            k_error = compare(
                f"{prefix} K cache",
                actual_k,
                expected_k,
            )

            v_error = compare(
                f"{prefix} V cache",
                actual_v,
                expected_v,
            )

            max_output_error = max(
                max_output_error, output_error
            )

            max_k_error = max(max_k_error, k_error)
            max_v_error = max(max_v_error, v_error)

            assert cache.layer_length(layer_idx) == start_pos + S

            # 使用参考输出作为下一层输入，
            # 避免前一层误差影响当前层的独立验证
            X = expected.contiguous()

        start_pos += S

        assert cache.seq_len == start_pos

        stage = "Prefill" if is_prefill else f"Decode {step}"

        print(
            f"PASS: B={B}, {stage}, "
            f"cache_len={start_pos}, "
            f"output_rel_l2={max_output_error:.6f}, "
            f"K_rel_l2={max_k_error:.6f}, "
            f"V_rel_l2={max_v_error:.6f}"
        )


def expect_value_error(fn):
    try:
        fn()
    except ValueError:
        return

    raise AssertionError("Expected ValueError")


def test_invalid_inputs(weights, rope_cos, rope_sin):
    config = weights.config
    w = weights.layers[0]

    cache = create_cache(config, 1)

    X = weights.embed_tokens[
        torch.zeros((1, 1), device=DEVICE, dtype=torch.long)
    ].contiguous()

    # 空 Cache 不允许直接 Decode
    expect_value_error(
        lambda: decoder_layer(
            X, w, config, cache, 0,
            rope_cos, rope_sin,
            is_prefill=False,
        )
    )

    # 正常 Prefill
    decoder_layer(
        X, w, config, cache, 0,
        rope_cos, rope_sin,
        is_prefill=True,
    )

    # 非空 Cache 不允许再次 Prefill
    expect_value_error(
        lambda: decoder_layer(
            X, w, config, cache, 0,
            rope_cos, rope_sin,
            is_prefill=True,
        )
    )

    # Decode 不允许一次输入多个 Token
    expect_value_error(
        lambda: decoder_layer(
            X.repeat(1, 2, 1),
            w, config, cache, 0,
            rope_cos, rope_sin,
            is_prefill=False,
        )
    )

    # RoPE 位置超出容量
    expect_value_error(
        lambda: decoder_layer(
            X, w, config, cache, 0,
            rope_cos[:1], rope_sin[:1],
            is_prefill=False,
        )
    )

    assert cache.layer_length(0) == 1

    print("PASS: Invalid decoder layer inputs")


@torch.inference_mode()
def main():
    torch.manual_seed(2026)

    print("Transformers:", transformers.__version__)
    print("Reference source:", inspect.getfile(Qwen2DecoderLayer))

    assert transformers.__version__ == "4.57.6"

    weights, tokenizer = load_model_weights()
    config = weights.config

    rope_cos, rope_sin = build_rope_cache(
        MAX_SEQ_LEN,
        config.head_dim,
        config.rope_theta,
        device=DEVICE,
        dtype=DTYPE,
    )

    hf_config = build_hf_config(config)

    rotary = Qwen2RotaryEmbedding(
        hf_config, device=DEVICE
    ).eval()

    reference_layers = [
        build_reference_layer(
            hf_config,
            i,
            weights.layers[i],
        )
        for i in range(config.num_hidden_layers)
    ]

    print("PASS: All reference layers loaded")

    cases = [
        # B, Prompt Length, Decode Steps
        (1, 37, 3),
        (2, 17, 2),
        (4, 1, 2),
        (1, 257, 2),
    ]

    for B, prompt_len, decode_steps in cases:
        run_case(
            weights,
            hf_config,
            reference_layers,
            rotary,
            rope_cos,
            rope_sin,
            B,
            prompt_len,
            decode_steps,
        )

    test_invalid_inputs(
        weights, rope_cos, rope_sin
    )

    torch.cuda.synchronize()

    print("\n" + "=" * 50)
    print("DECODER LAYER ALL CHECKS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    main()
