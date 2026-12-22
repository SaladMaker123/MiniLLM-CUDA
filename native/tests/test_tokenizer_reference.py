import json
import sys
from pathlib import Path

from transformers import AutoTokenizer


model_dir = sys.argv[1]
output_path = Path(sys.argv[2])

tokenizer = AutoTokenizer.from_pretrained(
    model_dir,
    local_files_only=True,
    use_fast=True,
)

texts = [
    "",
    "Hello",
    "Hello, world!",
    "What is CUDA?",
    "The capital of China is",
    "你好，世界！",
    "请介绍一下CUDA并行计算。",
    "CUDA算子与大语言模型推理",
    "こんにちは、世界！",
    "안녕하세요",
    "Hello 中文 日本語",
    "GPU 🚀 CUDA 😃",
    "café naïve résumé",
    "   leading and trailing   ",
    "\tHello\nWorld\r\n",
    "1234567890 3.1415926",
    "int main() { return 0; }",
    "a_b.c-d/e",
    "<|im_start|>user\nHello<|im_end|>\n",
    "<|endoftext|>",
    "<|im_start|><|im_end|>",
    "Hello" * 100,
]

cases = []

for index, text in enumerate(texts):
    ids = tokenizer.encode(
        text,
        add_special_tokens=False,
    )

    cases.append({
        "name": f"case_{index}",
        "text": text,
        "ids": ids,
        "decoded_raw": tokenizer.decode(
            ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        ),
        "decoded_clean": tokenizer.decode(
            ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ),
    })

chat_cases = []

for user_text, system_text in [
    ("What is CUDA?", None),
    ("请介绍一下你自己。", None),
    ("Explain GPU parallelism.", "Answer concisely."),
]:
    messages = []

    if system_text is not None:
        messages.append({
            "role": "system",
            "content": system_text,
        })

    messages.append({
        "role": "user",
        "content": user_text,
    })

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    ids = tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )

    chat_cases.append({
        "user": user_text,
        "system": system_text,
        "prompt": prompt,
        "ids": ids,
    })

result = {
    "vocab_size": len(tokenizer),
    "cases": cases,
    "chat_cases": chat_cases,
}

output_path.write_text(
    json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print(f"[PASS] Vocabulary size: {len(tokenizer)}")
print(f"[PASS] Text reference cases: {len(cases)}")
print(f"[PASS] Chat reference cases: {len(chat_cases)}")
