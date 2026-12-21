import copy
import json
import struct
import subprocess
import tempfile

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


EXE = "native/build/test_safetensors_reader"

MODEL = Path(
    ".cache/qwen2.5-0.5b-instruct/model.safetensors"
)

DTYPES = {
    torch.float16: "FP16",
    torch.bfloat16: "BF16",
    torch.float32: "FP32",
    torch.int32: "INT32",
    torch.int64: "INT64",
}


def compare_file(path):
    # 获取自研 C++ Reader 解析出的元数据
    result = subprocess.check_output(
        [EXE, str(path), "--manifest"],
        text=True,
    )

    manifest = json.loads(result)

    # 自研 C++ Reader 依次输出全部权重数据
    proc = subprocess.Popen(
        [EXE, str(path), "--raw"],
        stdout=subprocess.PIPE,
    )

    count = 0
    total_bytes = 0

    try:
        # 使用官方 Safetensors 库作为参考
        with safe_open(
            str(path),
            framework="pt",
            device="cpu",
        ) as ref:

            names = sorted(ref.keys())

            assert set(names) == set(manifest)

            for name in names:
                tensor = ref.get_tensor(name)

                info = manifest[name]

                # 检查 Shape
                assert info["shape"] == list(tensor.shape), name

                # 检查 DType
                assert info["dtype"] == DTYPES[tensor.dtype], name

                expected_bytes = (
                    tensor.numel() * tensor.element_size()
                )

                assert info["bytes"] == expected_bytes, name

                # 保留原始二进制数据，不进行浮点转换
                expected = (
                    tensor.reshape(-1)
                    .view(torch.uint8)
                    .numpy()
                    .tobytes()
                )

                actual = proc.stdout.read(expected_bytes)

                assert len(actual) == expected_bytes, name

                # 逐字节比较
                assert actual == expected, \
                    f"Raw data mismatch: {name}"

                count += 1
                total_bytes += expected_bytes

                print(
                    f"[PASS] {name}, "
                    f"dtype={info['dtype']}, "
                    f"shape={info['shape']}, "
                    f"bytes={expected_bytes}",
                    flush=True,
                )

        assert proc.stdout.read(1) == b""
        assert proc.wait() == 0

    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

        proc.stdout.close()

    print(f"[PASS] Compared {count} tensors")
    print(f"[PASS] Compared {total_bytes} raw bytes")


def write_file(path, header, payload=b""):
    if isinstance(header, dict):
        header = json.dumps(header).encode()

    path.write_bytes(
        struct.pack("<Q", len(header))
        + header
        + payload
    )


def invalid_tests(directory):
    path = directory / "invalid.safetensors"

    base = {
        "x": {
            "dtype": "F16",
            "shape": [2],
            "data_offsets": [0, 4],
        }
    }

    mutations = [
        ("unsupported dtype", {"dtype": "U8"}, 4),
        ("negative dimension", {"shape": [-2]}, 4),
        ("non-integer dimension", {"shape": [2.5]}, 4),
        ("byte size mismatch", {"shape": [3]}, 4),
        ("size overflow", {"shape": [2**62, 8]}, 4),
        ("negative offset", {"data_offsets": [-1, 3]}, 4),
        ("reversed offsets", {"data_offsets": [4, 0]}, 4),
        ("offset outside file", {"data_offsets": [0, 8]}, 4),
        ("data gap", {"data_offsets": [2, 6]}, 6),
        ("trailing data", {}, 6),
    ]

    def reject(name):
        print(f"CASE: {name}", flush=True)

        subprocess.run(
            [EXE, str(path), "--expect-invalid"],
            check=True,
        )

    for name, values, size in mutations:
        header = copy.deepcopy(base)
        header["x"].update(values)

        write_file(path, header, bytes(size))

        reject(name)

    header = copy.deepcopy(base)

    header["y"] = {
        "dtype": "F16",
        "shape": [2],
        "data_offsets": [0, 4],
    }

    write_file(path, header, bytes(4))
    reject("Overlapping data ranges")

    write_file(path, b"{ invalid json", bytes(4))
    reject("Invalid JSON")

    write_file(
        path,
        b'{"x":{"dtype":"F16","dtype":"BF16",'
        b'"shape":[2],"data_offsets":[0,4]}}',
        bytes(4),
    )
    reject("Duplicate JSON key")

    header = copy.deepcopy(base)
    header["__metadata__"] = {"invalid": 123}

    write_file(path, header, bytes(4))
    reject("Invalid metadata")

    path.write_bytes(b"\x00" * 4)
    reject("Truncated header length")

    path.write_bytes(struct.pack("<Q", 100))
    reject("Truncated JSON header")

    path.write_bytes(struct.pack("<Q", 2**64 - 1))
    reject("Oversized header")

    path.unlink()
    reject("Missing file")

    print("[PASS] All invalid file tests passed")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)

        fixture = directory / "fixture.safetensors"

        save_file(
            {
                "fp16": torch.tensor(
                    [1.0, -2.5, 3.0],
                    dtype=torch.float16,
                ),
                "bf16": torch.arange(
                    12, dtype=torch.bfloat16
                ).reshape(3, 4),
                "fp32": torch.arange(
                    15, dtype=torch.float32
                ).reshape(3, 5),
                "int32": torch.tensor(
                    [1, -2, 3], dtype=torch.int32
                ),
                "scalar": torch.tensor(
                    7, dtype=torch.int64
                ),
                "empty": torch.empty(
                    (2, 0), dtype=torch.float16
                ),
            },
            str(fixture),
            metadata={"format": "pt"},
        )

        print("========== SYNTHETIC FILE ==========")
        compare_file(fixture)

        subprocess.run(
            [EXE, str(fixture), "--read-errors"],
            check=True,
        )

        print("========== INVALID FILES ==========")
        invalid_tests(directory)

    print("========== REAL QWEN MODEL ==========")
    compare_file(MODEL)

    print("[PASS] All Safetensors reference tests passed")


if __name__ == "__main__":
    main()
