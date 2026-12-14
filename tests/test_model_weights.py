import torch

from minillm.model_weights import load_model_weights


def check_tensor(name, tensor, expected_shape):

    assert tensor is not None, name

    assert tuple(tensor.shape) == expected_shape, (
        name,
        tensor.shape,
        expected_shape,
    )

    assert tensor.dtype == torch.float16, name

    assert tensor.is_cuda, name

    assert tensor.is_contiguous(), name


def main():

    weights, tokenizer = load_model_weights()

    config = weights.config

    print("\n========== MODEL CONFIG ==========")

    for name, value in vars(config).items():

        print(f"{name}: {value}")

    assert config.hidden_size == 896
    assert config.intermediate_size == 4864

    assert config.num_hidden_layers == 24
    assert config.num_attention_heads == 14
    assert config.num_key_value_heads == 2

    assert config.head_dim == 64
    assert config.group_size == 7

    assert config.vocab_size == 151936

    assert len(weights.layers) == 24

    print("\n========== GLOBAL WEIGHTS ==========")

    check_tensor(
        "Embedding",
        weights.embed_tokens,
        (151936, 896),
    )

    check_tensor(
        "Final RMSNorm",
        weights.final_norm,
        (896,),
    )

    check_tensor(
        "LM Head",
        weights.lm_head,
        (151936, 896),
    )

    print("Global weights: PASS")

    print("\n========== LAYER WEIGHTS ==========")

    expected_shapes = {

        "input_layernorm": (896,),

        "q_weight": (896, 896),
        "q_bias": (896,),

        "k_weight": (128, 896),
        "k_bias": (128,),

        "v_weight": (128, 896),
        "v_bias": (128,),

        "o_weight": (896, 896),

        "post_attention_layernorm": (896,),

        "gate_weight": (4864, 896),

        "up_weight": (4864, 896),

        "down_weight": (896, 4864),
    }

    for i, layer in enumerate(weights.layers):

        for name, shape in expected_shapes.items():

            check_tensor(
                f"Layer {i}: {name}",
                getattr(layer, name),
                shape,
            )

        print(f"Layer {i:02d}: PASS")

    print("\n========== TIED WEIGHTS ==========")

    shared = (
        weights.embed_tokens.data_ptr()
        == weights.lm_head.data_ptr()
    )

    if config.tie_word_embeddings:

        assert shared

    print(f"Embedding / LM Head shared: {shared}")

    print("\n========== TOKENIZER ==========")

    input_ids = tokenizer(
        "Explain CUDA programming.",
        return_tensors="pt",
    ).input_ids

    assert input_ids.numel() > 0

    assert input_ids.min().item() >= 0

    assert (
        input_ids.max().item()
        < config.vocab_size
    )

    print(f"Token IDs: {input_ids.tolist()}")
    print(f"Token shape: {tuple(input_ids.shape)}")

    print("\n========== GPU MEMORY ==========")

    torch.cuda.synchronize()

    allocated = (
        torch.cuda.memory_allocated()
        / 1024**3
    )

    reserved = (
        torch.cuda.memory_reserved()
        / 1024**3
    )

    print(f"Allocated: {allocated:.3f} GiB")
    print(f"Reserved:  {reserved:.3f} GiB")

    print("\n======================================")

    print("MODEL WEIGHTS ALL CHECKS PASSED")

    print("======================================")


if __name__ == "__main__":

    main()
