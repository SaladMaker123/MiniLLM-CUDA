import json
import subprocess

from pathlib import Path

import torch


EXE = "native/build/test_rope_table"

CONFIG = Path(
    ".cache/qwen2.5-0.5b-instruct/config.json"
)


def main():
    config = json.loads(CONFIG.read_text())

    capacity = config["max_position_embeddings"]

    D = config["hidden_size"] // config["num_attention_heads"]

    theta = config["rope_theta"]

    # 获取自研 RoPE Table
    raw = subprocess.check_output(
        [EXE, str(CONFIG), "--dump"]
    )

    actual = torch.frombuffer(
        bytearray(raw),
        dtype=torch.float16,
    ).reshape(2, capacity, D // 2)

    device = "cuda"

    # 原项目的 PyTorch 参考实现
    indices = torch.arange(
        0, D, 2,
        dtype=torch.float32,
        device=device,
    )

    inv_freq = 1.0 / (
        theta ** (indices / D)
    )

    positions = torch.arange(
        capacity,
        dtype=torch.float32,
        device=device,
    )

    angles = torch.outer(
        positions, inv_freq
    )

    expected = torch.stack(
        [
            angles.cos().to(torch.float16),
            angles.sin().to(torch.float16),
        ]
    ).cpu()

    assert actual.shape == expected.shape

    assert torch.isfinite(actual).all()

    # 位置0的旋转角度必须为0
    assert torch.all(actual[0, 0] == 1)

    assert torch.all(actual[1, 0] == 0)

    for i, name in enumerate(["COS", "SIN"]):
        diff = (
            actual[i].float()
            - expected[i].float()
        ).abs()

        short_error = diff[:8192].max().item()

        full_error = diff.max().item()

        print(
            f"[PASS] {name} first 8192 positions: "
            f"max_error={short_error:.8f}"
        )

        print(
            f"[PASS] {name} all {capacity} positions: "
            f"max_error={full_error:.8f}"
        )

        # CPU 与 GPU 的 FP32 数学函数实现可能有微小差异
        assert short_error <= 0.0015, name
        assert full_error <= 0.005, name

    print("[PASS] All RoPE Table reference tests passed")


if __name__ == "__main__":
    main()
