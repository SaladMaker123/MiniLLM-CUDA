import torch


@torch.inference_mode()
def generate(
    model,
    input_ids,
    *,
    max_new_tokens=128,
    eos_token_ids=None,
    pad_token_id=None,
):
    model._validate_input(input_ids)

    B, S = input_ids.shape
    vocab_size = model.config.vocab_size

    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("Invalid max_new_tokens")

    if max_new_tokens == 0:
        return input_ids.new_empty((B, 0))

    if S + max_new_tokens - 1 > model.max_seq_len:
        raise ValueError("Generation exceeds cache capacity")

    # 处理 EOS Token
    if eos_token_ids is None:
        eos_ids = []
    elif isinstance(eos_token_ids, int):
        eos_ids = [eos_token_ids]
    else:
        eos_ids = list(eos_token_ids)

    if any(
        type(t) is not int or not 0 <= t < vocab_size
        for t in eos_ids
    ):
        raise ValueError("Invalid EOS token")

    if pad_token_id is None:
        pad_token_id = eos_ids[0] if eos_ids else 0

    if not 0 <= pad_token_id < vocab_size:
        raise ValueError("Invalid padding token")

    eos = torch.tensor(
        eos_ids,
        device=input_ids.device,
        dtype=torch.long,
    )

    finished = torch.zeros(
        B,
        device=input_ids.device,
        dtype=torch.bool,
    )

    generated = []

    # 1. Prefill
    logits, cache = model.prefill(input_ids)

    for step in range(max_new_tokens):

        # 2. Greedy Decoding
        next_token = logits[:, -1, :].argmax(
            dim=-1
        )

        if eos_ids:
            next_token = torch.where(
                finished,
                pad_token_id,
                next_token,
            )

        next_token = next_token.unsqueeze(1)

        generated.append(next_token)

        # 3. 检查 EOS
        if eos_ids:
            reached_eos = (
                next_token == eos.unsqueeze(0)
            ).any(dim=-1)

            finished = finished | reached_eos

            if finished.all().item():
                break

        # 最后一个 Token 不需要继续 Decode
        if step + 1 == max_new_tokens:
            break

        # 4. Decode
        logits = model.decode(
            next_token,
            cache,
        )

    return torch.cat(generated, dim=1)
