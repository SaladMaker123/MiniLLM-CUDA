import sys
import json
import math
import copy
import subprocess

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


EXE = "native/build/test_model_weights"

MODEL_DIR = Path(".cache/qwen2.5-0.5b-instruct")


def make_fixture(directory, tied):
    directory.mkdir(parents=True, exist_ok=True)

    config = {
        "model_type": "qwen2",
        "hidden_act": "silu",
        "vocab_size": 17,
        "hidden_size": 128,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "tie_word_embeddings": tied,
        "use_sliding_window": False,
    }

    tensors = {}

    dtypes = [
        torch.bfloat16,
        torch.float32,
        torch.float16,
    ]

    def add(name, shape):
        count = math.prod(shape)

        data = (
            torch.arange(count, dtype=torch.float32)
            .reshape(shape) % 101 - 50
        ) / 64

        dtype = dtypes[len(tensors) % len(dtypes)]

        tensors[name] = data.to(dtype).contiguous()

    add("model.embed_tokens.weight", (17, 128))

    for i in range(2):
        p = f"model.layers.{i}."

        add(p + "input_layernorm.weight", (128,))

        add(p + "self_attn.q_proj.weight", (128, 128))
        add(p + "self_attn.q_proj.bias", (128,))

        add(p + "self_attn.k_proj.weight", (64, 128))
        add(p + "self_attn.k_proj.bias", (64,))

        add(p + "self_attn.v_proj.weight", (64, 128))
        add(p + "self_attn.v_proj.bias", (64,))

        add(p + "self_attn.o_proj.weight", (128, 128))

        add(p + "post_attention_layernorm.weight", (128,))

        add(p + "mlp.gate_proj.weight", (32, 128))
        add(p + "mlp.up_proj.weight", (32, 128))
        add(p + "mlp.down_proj.weight", (128, 32))

    add("model.norm.weight", (128,))

    if not tied:
        add("lm_head.weight", (17, 128))

    # 增加 BF16 / FP32 转换边界值检查
    for name, dtype in [
        ("model.layers.0.self_attn.q_proj.bias", torch.bfloat16),
        ("model.layers.0.self_attn.k_proj.bias", torch.float32),
    ]:
        edge = torch.tensor(
            [
                0.0, -0.0,
                1.0, -1.0,
                2**-24, -(2**-24),
                2**-25, -(2**-25),
                2**-14, -(2**-14),
                65504.0, -65504.0,
                65520.0, -65520.0,
                float("inf"), -float("inf"),
                1.00048828125,
            ],
            dtype=dtype,
        )

        tensor = tensors[name].to(dtype)

        tensor[:edge.numel()] = edge

        tensors[name] = tensor.contiguous()

    (directory / "config.json").write_text(
        json.dumps(config)
    )

    save_file(
        tensors,
        str(directory / "model.safetensors")
    )

    return config, tensors


def compare_weights(directory, mode="--raw"):
    config = directory / "config.json"
    path = directory / "model.safetensors"

    proc = subprocess.Popen(
        [EXE, str(config), str(path), mode],
        stdout=subprocess.PIPE,
    )

    count = 0
    total_bytes = 0

    try:
        with safe_open(
            str(path),
            framework="pt",
            device="cpu",
        ) as ref:

            for name in sorted(ref.keys()):
                tensor = ref.get_tensor(name)

                # PyTorch FP16 转换参考结果
                expected = (
                    tensor.to(torch.float16)
                    .reshape(-1)
                    .view(torch.uint8)
                    .numpy()
                    .tobytes()
                )

                actual = proc.stdout.read(len(expected))

                assert len(actual) == len(expected), name

                assert actual == expected, (
                    f"FP16 weight mismatch: {name}"
                )

                count += 1
                total_bytes += len(expected)

                print(
                    f"[PASS] {name}, "
                    f"FP16 bytes={len(expected)}",
                    flush=True,
                )

        assert proc.stdout.read(1) == b""
        assert proc.wait() == 0

    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

        proc.stdout.close()

    print(
        f"[PASS] {directory.name}, "
        f"mode={mode}, tensors={count}, "
        f"bytes={total_bytes}"
    )


def invalid_tests(directory, config, tensors):
    directory.mkdir(parents=True, exist_ok=True)

    config_path = directory / "config.json"

    config_path.write_text(json.dumps(config))

    cases = {}

    # 缺少权重
    data = dict(tensors)
    del data["model.norm.weight"]
    cases["missing_weight"] = data

    # 权重形状错误：在最后一层加载时触发
    data = dict(tensors)
    data["model.layers.1.mlp.down_proj.weight"] = (
        torch.zeros(1, dtype=torch.float16)
    )
    cases["wrong_shape"] = data

    # 不支持的数据类型
    data = dict(tensors)
    data["model.norm.weight"] = (
        torch.zeros(128, dtype=torch.int32)
    )
    cases["wrong_dtype"] = data

    # 权重名称错误，但数量不变
    data = dict(tensors)
    data["wrong_name"] = data.pop("model.norm.weight")
    cases["wrong_name"] = data

    for name, data in cases.items():
        path = directory / f"{name}.safetensors"

        save_file(data, str(path))

        print(f"CASE: {name}", flush=True)

        subprocess.run(
            [EXE, str(config_path), str(path),
             "--expect-invalid"],
            check=True,
        )

    # 权重共享配置与权重文件不匹配
    wrong_config = copy.deepcopy(config)
    wrong_config["tie_word_embeddings"] = False

    path = directory / "wrong_config.json"

    path.write_text(json.dumps(wrong_config))

    valid_weights = directory / "valid.safetensors"

    save_file(tensors, str(valid_weights))

    subprocess.run(
        [EXE, str(path), str(valid_weights),
         "--expect-invalid"],
        check=True,
    )

    print("[PASS] All invalid model tests passed")


def main():
    root = Path(sys.argv[1])

    tied = root / "tied"
    untied = root / "untied"

    config, tensors = make_fixture(tied, True)

    make_fixture(untied, False)

    print("========== SYNTHETIC TIED MODEL ==========")
    compare_weights(tied)

    print("========== SYNTHETIC UNTIED MODEL ==========")
    compare_weights(untied)

    print("========== CPU LOADING ==========")
    compare_weights(tied, "--cpu-raw")

    print("========== INVALID MODELS ==========")
    invalid_tests(root / "invalid", config, tensors)

    print("========== REAL QWEN MODEL ==========")
    compare_weights(MODEL_DIR)

    print("[PASS] All model weight reference tests passed")


if __name__ == "__main__":
    main()
