import sys
import math

from pathlib import Path

import torch

from transformers import AutoTokenizer

from minillm.model_weights import load_model_weights
from minillm.model import MiniLLM
from minillm.generation import generate


mode = sys.argv[1]
root = Path(sys.argv[2])
model_dir = Path(sys.argv[3])

tokenizer = AutoTokenizer.from_pretrained(
    str(model_dir),
    local_files_only=True,
)


def save(tensor, path):
    path.write_bytes(
        tensor.contiguous().cpu().numpy().tobytes()
    )


def read(path, shape):
    return torch.from_file(
        str(path),
        shared=False,
        size=math.prod(shape),
        dtype=torch.int64,
    ).reshape(shape).cuda()


if mode == "--prepare":
    root.mkdir(parents=True, exist_ok=True)

    cases = []

    prompts = [
        "The capital of France is",
        "GPU memory is",
        "人工智能是一种",
    ]

    for i, prompt in enumerate(prompts):
        ids = tokenizer(
            prompt,
            return_tensors="pt",
        )["input_ids"]

        cases.append(
            (f"prompt_{i}", ids, 16)
        )

    torch.manual_seed(12345)

    for B in (1, 2, 4):
        ids = torch.randint(
            0, len(tokenizer), (B, 37),
            dtype=torch.int64,
        )

        cases.append(
            (f"random_b{B}", ids, 8)
        )

    with (root / "manifest.txt").open("w") as manifest:
        for name, ids, T in cases:
            B, S = ids.shape

            save(
                ids,
                root / f"{name}_input.bin",
            )

            manifest.write(
                f"{name} {B} {S} {T}\n"
            )

    print(
        f"[PASS] Prepared {len(cases)} generation cases"
    )


elif mode == "--compare":
    with torch.inference_mode():
        weights, _ = load_model_weights(
            str(model_dir)
        )

        model = MiniLLM(
            weights,
            max_seq_len=512,
        )

        passed = 0

        for line in (
            root / "manifest.txt"
        ).read_text().splitlines():

            name, B, S, T = line.split()
            B, S, T = map(int, (B, S, T))

            ids = read(
                root / f"{name}_input.bin",
                (B, S),
            )

            native = read(
                root / f"{name}_output.bin",
                (B, T),
            )

            legacy = generate(
                model,
                ids,
                max_new_tokens=T,
            )

            matches = (
                native == legacy
            ).sum().item()

            # Teacher-forced 检查：
            # 始终向旧模型输入 Native 生成的历史 Token，
            # 避免第一次 Token 不同导致后续误差累积。
            logits, cache = model.prefill(ids)

            max_gap = 0.0
            teacher_matches = 0

            for step in range(T):
                scores = logits[:, -1, :].float()

                selected = native[:, step]

                best = scores.argmax(dim=-1)

                teacher_matches += (
                    selected == best
                ).sum().item()

                selected_score = scores.gather(
                    1, selected.unsqueeze(1)
                ).squeeze(1)

                gap = (
                    scores.max(dim=-1).values -
                    selected_score
                ).max().item()

                max_gap = max(max_gap, gap)

                if step + 1 < T:
                    logits = model.decode(
                        selected.unsqueeze(1)
                        .contiguous(),
                        cache,
                    )

            # 允许 FP16 近似相等的候选产生差异
            assert max_gap <= 0.5, (
                name, "Unexpected logit gap", max_gap
            )

            print(
                f"[PASS] {name} "
                f"free_match={matches}/{B*T} "
                f"teacher_match={teacher_matches}/{B*T} "
                f"max_logit_gap={max_gap:.8f}",
                flush=True,
            )

            if name.startswith("prompt_"):
                print("Prompt:")
                print(tokenizer.decode(ids[0]))

                print("Native:")
                print(
                    tokenizer.decode(
                        native[0],
                        skip_special_tokens=True,
                    )
                )

                print("Legacy:")
                print(
                    tokenizer.decode(
                        legacy[0],
                        skip_special_tokens=True,
                    )
                )

            passed += 1

        assert passed == 6

        print(
            f"[PASS] All generation comparisons: {passed} cases"
        )

else:
    raise ValueError("Unknown mode")
