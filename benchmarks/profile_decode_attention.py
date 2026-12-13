import argparse
import torch

from minillm.extension import get_extension


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        default="v0"
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=1
    )

    parser.add_argument(
        "--seq-len",
        type=int,
        default=4096
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    module = get_extension()

    op = getattr(
        module,
        f"decode_attention_{args.version}"
    )

    Q = torch.randn(
        args.batch, 14, 1, 64,
        device="cuda",
        dtype=torch.float16
    )

    K = torch.randn(
        args.batch, 2, args.seq_len, 64,
        device="cuda",
        dtype=torch.float16
    )

    V = torch.randn_like(K)

    for _ in range(20):
        output = op(Q, K, V)

    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()

    output = op(Q, K, V)

    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStop()

    print("Output shape:", tuple(output.shape))
    print("Version:", args.version)
    print("Batch:", args.batch)
    print("KV Length:", args.seq_len)
    print("========== PROFILE PASS ==========")


if __name__ == "__main__":
    main()
