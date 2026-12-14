import argparse
import torch

from .model_weights import load_model_weights
from .model import MiniLLM
from .generation import generate


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="MiniLLM-CUDA Inference"
    )

    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=8192,
    )

    parser.add_argument(
        "--ignore-eos",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.prompt.strip():
        parser.error("Prompt must not be empty")

    if args.max_new_tokens <= 0:
        parser.error("max-new-tokens must be positive")

    if args.max_seq_len <= 0:
        parser.error("max-seq-len must be positive")

    # 加载模型权重
    weights, tokenizer = load_model_weights()

    model = MiniLLM(
        weights,
        max_seq_len=args.max_seq_len,
    )

    # 构建 Qwen 对话模板
    messages = [
        {
            "role": "user",
            "content": args.prompt,
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    input_ids = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids.to(model.device)

    # 检查 KV Cache 容量
    if (
        input_ids.shape[1]
        + args.max_new_tokens - 1
        > args.max_seq_len
    ):
        parser.error("Generation exceeds cache capacity")

    # 设置 EOS 结束条件
    eos_ids = None

    if not args.ignore_eos:
        vocab = tokenizer.get_vocab()
        eos_ids = []

        if tokenizer.eos_token_id is not None:
            eos_ids.append(tokenizer.eos_token_id)

        for token in ["<|im_end|>", "<|endoftext|>"]:
            if token in vocab:
                eos_ids.append(vocab[token])

        eos_ids = sorted(set(eos_ids))

    # 使用自研 CUDA 模型生成 Token
    generated_ids = generate(
        model,
        input_ids,
        max_new_tokens=args.max_new_tokens,
        eos_token_ids=eos_ids,
        pad_token_id=tokenizer.pad_token_id,
    )

    # 将生成的 Token 转换为文本
    response = tokenizer.decode(
        generated_ids[0].tolist(),
        skip_special_tokens=True,
    )

    print("\n========== MiniLLM-CUDA ==========")
    print("Prompt:", args.prompt)
    print("\nResponse:")
    print(response)

    print("\n========== Generation Info ==========")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Precision:", model.dtype)
    print("Input tokens:", input_ids.shape[1])
    print("Generated tokens:", generated_ids.shape[1])
    print("=====================================")


if __name__ == "__main__":
    main()
