from dataclasses import dataclass
from typing import List, Optional

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


# ============================================================
# 模型配置
# ============================================================

@dataclass
class ModelConfig:

    vocab_size: int
    hidden_size: int
    intermediate_size: int

    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int

    head_dim: int
    group_size: int

    rms_norm_eps: float
    rope_theta: float

    max_position_embeddings: int

    tie_word_embeddings: bool


# ============================================================
# 单层 Transformer 权重
# ============================================================

@dataclass
class LayerWeights:

    input_layernorm: torch.Tensor

    q_weight: torch.Tensor
    q_bias: Optional[torch.Tensor]

    k_weight: torch.Tensor
    k_bias: Optional[torch.Tensor]

    v_weight: torch.Tensor
    v_bias: Optional[torch.Tensor]

    o_weight: torch.Tensor

    post_attention_layernorm: torch.Tensor

    gate_weight: torch.Tensor
    up_weight: torch.Tensor
    down_weight: torch.Tensor


# ============================================================
# 完整模型权重
# ============================================================

@dataclass
class ModelWeights:

    config: ModelConfig

    embed_tokens: torch.Tensor

    layers: List[LayerWeights]

    final_norm: torch.Tensor

    lm_head: torch.Tensor


# ============================================================
# 权重提取
# ============================================================

def get_weight(
    tensor: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:

    if tensor is None:
        return None

    return tensor.detach().contiguous()


# ============================================================
# 模型权重加载
# ============================================================

def load_model_weights(
    model_id=MODEL_ID,
    device="cuda",
):

    print(f"Loading tokenizer: {model_id}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_id
    )

    print(f"Loading model: {model_id}")

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
    )

    model.eval()

    model.requires_grad_(False)

    model = model.to(device)

    hf_config = model.config

    assert hf_config.model_type == "qwen2"

    head_dim = getattr(
        hf_config,
        "head_dim",
        None,
    )

    if head_dim is None:

        head_dim = (
            hf_config.hidden_size
            // hf_config.num_attention_heads
        )

    config = ModelConfig(

        vocab_size=hf_config.vocab_size,

        hidden_size=hf_config.hidden_size,

        intermediate_size=(
            hf_config.intermediate_size
        ),

        num_hidden_layers=(
            hf_config.num_hidden_layers
        ),

        num_attention_heads=(
            hf_config.num_attention_heads
        ),

        num_key_value_heads=(
            hf_config.num_key_value_heads
        ),

        head_dim=head_dim,

        group_size=(
            hf_config.num_attention_heads
            // hf_config.num_key_value_heads
        ),

        rms_norm_eps=hf_config.rms_norm_eps,

        rope_theta=hf_config.rope_theta,

        max_position_embeddings=(
            hf_config.max_position_embeddings
        ),

        tie_word_embeddings=(
            hf_config.tie_word_embeddings
        ),
    )

    layers = []

    # 提取所有 Transformer Layer 权重

    for layer in model.model.layers:

        attention = layer.self_attn

        mlp = layer.mlp

        layer_weights = LayerWeights(

            input_layernorm=get_weight(
                layer.input_layernorm.weight
            ),

            q_weight=get_weight(
                attention.q_proj.weight
            ),

            q_bias=get_weight(
                attention.q_proj.bias
            ),

            k_weight=get_weight(
                attention.k_proj.weight
            ),

            k_bias=get_weight(
                attention.k_proj.bias
            ),

            v_weight=get_weight(
                attention.v_proj.weight
            ),

            v_bias=get_weight(
                attention.v_proj.bias
            ),

            o_weight=get_weight(
                attention.o_proj.weight
            ),

            post_attention_layernorm=get_weight(
                layer.post_attention_layernorm.weight
            ),

            gate_weight=get_weight(
                mlp.gate_proj.weight
            ),

            up_weight=get_weight(
                mlp.up_proj.weight
            ),

            down_weight=get_weight(
                mlp.down_proj.weight
            ),
        )

        layers.append(layer_weights)

    # 提取 Embedding、Final Norm 和 LM Head

    weights = ModelWeights(

        config=config,

        embed_tokens=get_weight(
            model.model.embed_tokens.weight
        ),

        layers=layers,

        final_norm=get_weight(
            model.model.norm.weight
        ),

        lm_head=get_weight(
            model.lm_head.weight
        ),
    )

    # 删除原始模型对象，保留提取的权重 Tensor

    del model

    print("Model weights loaded successfully.")

    return weights, tokenizer
