import sys
import json
import math

from pathlib import Path

import torch
from safetensors import safe_open

from minillm.model_weights import ModelConfig, LayerWeights
from minillm.kv_cache import KVCache
from minillm.decoder_layer import decoder_layer
from minillm.model_ops import build_rope_cache


root = Path(sys.argv[1])
model_dir = Path(sys.argv[2])

raw = json.loads(
    (model_dir / "config.json").read_text()
)

config = ModelConfig(
    vocab_size=raw["vocab_size"],
    hidden_size=raw["hidden_size"],
    intermediate_size=raw["intermediate_size"],
    num_hidden_layers=1,
    num_attention_heads=raw["num_attention_heads"],
    num_key_value_heads=raw["num_key_value_heads"],
    head_dim=(
        raw["hidden_size"] //
        raw["num_attention_heads"]
    ),
    group_size=(
        raw["num_attention_heads"] //
        raw["num_key_value_heads"]
    ),
    rms_norm_eps=raw["rms_norm_eps"],
    rope_theta=raw["rope_theta"],
    max_position_embeddings=raw["max_position_embeddings"],
    tie_word_embeddings=raw["tie_word_embeddings"],
)


def read(name, shape):
    return torch.from_file(
        str(root / name),
        shared=False,
        size=math.prod(shape),
        dtype=torch.float16,
    ).reshape(shape).cuda()


def load_layer(index):
    with safe_open(
        str(model_dir / "model.safetensors"),
        framework="pt",
        device="cpu",
    ) as f:

        prefix = f"model.layers.{index}."

        def get(name):
            return f.get_tensor(
                prefix + name
            ).to(torch.float16).cuda().contiguous()

        return LayerWeights(
            input_layernorm=get(
                "input_layernorm.weight"
            ),
            q_weight=get("self_attn.q_proj.weight"),
            q_bias=get("self_attn.q_proj.bias"),
            k_weight=get("self_attn.k_proj.weight"),
            k_bias=get("self_attn.k_proj.bias"),
            v_weight=get("self_attn.v_proj.weight"),
            v_bias=get("self_attn.v_proj.bias"),
            o_weight=get("self_attn.o_proj.weight"),
            post_attention_layernorm=get(
                "post_attention_layernorm.weight"
            ),
            gate_weight=get("mlp.gate_proj.weight"),
            up_weight=get("mlp.up_proj.weight"),
            down_weight=get("mlp.down_proj.weight"),
        )


def new_cache(batch):
    return KVCache(
        num_layers=1,
        batch_size=batch,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        max_seq_len=512,
    )


def compare(actual, expected, name, limit):
    actual = actual.float()
    expected = expected.float()

    assert torch.isfinite(actual).all(), name
    assert torch.isfinite(expected).all(), name

    error = actual - expected

    max_error = error.abs().max().item()

    rel_l2 = (
        torch.linalg.vector_norm(error) /
        torch.linalg.vector_norm(expected).clamp_min(1e-8)
    ).item()

    max_ref = expected.abs().max().item()

    assert rel_l2 <= limit, (
        name, "relative_l2", rel_l2
    )

    assert max_error <= 0.005 + 2 * limit * max_ref, (
        name, "max_error", max_error
    )

    return max_error, rel_l2


with torch.inference_mode():

    # 对照一：使用与 C++ 完全相同的 RoPE 参数表
    native_cos = read("cos.bin", (512, 32))
    native_sin = read("sin.bin", (512, 32))

    # 对照二：使用原 Python 路径生成的 RoPE 参数表
    legacy_cos, legacy_sin = build_rope_cache(
        512,
        config.head_dim,
        config.rope_theta,
    )

    weights = {}
    cache_exact = {}
    cache_legacy = {}

    passed = 0

    for line in (
        root / "manifest.txt"
    ).read_text().splitlines():

        name, step, layer, B, S, old = line.split()

        step, layer, B, S, old = map(
            int, (step, layer, B, S, old)
        )

        prefix = f"{name}_{step}"
        shape = (B, S, config.hidden_size)

        if layer not in weights:
            weights[layer] = load_layer(layer)

        if step == 0:
            cache_exact[name] = new_cache(B)
            cache_legacy[name] = new_cache(B)

        X = read(f"{prefix}_input.bin", shape)
        Y = read(f"{prefix}_output.bin", shape)

        cache_shape = (
            B,
            config.num_key_value_heads,
            old + S,
            config.head_dim,
        )

        K = read(f"{prefix}_k.bin", cache_shape)
        V = read(f"{prefix}_v.bin", cache_shape)

        # 使用相同 RoPE 表，检查算子组合本身
        exact = decoder_layer(
            X,
            weights[layer],
            config,
            cache_exact[name],
            0,
            native_cos,
            native_sin,
            is_prefill=(step == 0),
        )

        ref_k, ref_v = cache_exact[name].get(0)

        e1, r1 = compare(
            Y, exact, prefix + "_same_rope", 1e-3
        )

        compare(K, ref_k, prefix + "_k", 1e-3)
        compare(V, ref_v, prefix + "_v", 1e-3)

        # 对照真实的旧版 Python 推理路径
        legacy = decoder_layer(
            X,
            weights[layer],
            config,
            cache_legacy[name],
            0,
            legacy_cos,
            legacy_sin,
            is_prefill=(step == 0),
        )

        old_k, old_v = cache_legacy[name].get(0)

        e2, r2 = compare(
            Y, legacy, prefix + "_legacy", 5e-3
        )

        compare(K, old_k, prefix + "_legacy_k", 5e-3)
        compare(V, old_v, prefix + "_legacy_v", 5e-3)

        print(
            f"[PASS] {prefix} "
            f"layer={layer} "
            f"same_rope_max_error={e1:.8f} "
            f"same_rope_rel_l2={r1:.8f} "
            f"legacy_max_error={e2:.8f} "
            f"legacy_rel_l2={r2:.8f}",
            flush=True,
        )

        passed += 1

    assert passed == 15

    print(f"[PASS] Real Decoder Layer comparison: {passed} cases")
