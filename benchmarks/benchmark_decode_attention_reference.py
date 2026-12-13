import csv
import torch
import torch.nn.functional as F
import flashinfer

from pathlib import Path

from benchmark_decode_attention import (
    BATCH_SIZES,
    SEQ_LENGTHS,
    FLUSH_BYTES,
    make_inputs,
    benchmark_warm_event,
    benchmark_warm_graph,
    benchmark_cold_event,
)


def reference(Q, K, V):
    group = Q.size(1) // K.size(1)

    q = Q.float()
    k = K.float().repeat_interleave(group, dim=1)
    v = V.float().repeat_interleave(group, dim=1)

    score = torch.matmul(
        q, k.transpose(-2, -1)
    ) * 0.125

    return torch.matmul(
        torch.softmax(score, dim=-1),
        v
    ).half()


def make_flashinfer_fn(
    Q, K, V,
    use_tensor_cores,
    native
):
    B, HQ, _, D = Q.shape
    HKV = K.size(1)
    S = K.size(2)

    # Single-request Decode

    if B == 1:
        q = Q.view(HQ, D)

        if native:
            k = K[0].transpose(0, 1).contiguous()
            v = V[0].transpose(0, 1).contiguous()
            layout = "NHD"
        else:
            k = K[0]
            v = V[0]
            layout = "HND"

        def fn():
            output = flashinfer.decode.single_decode_with_kv_cache(
                q,
                k,
                v,
                kv_layout=layout,
                use_tensor_cores=use_tensor_cores,
                sm_scale=0.125
            )

            return output.view(B, HQ, 1, D)

        return fn

    # Batch Decode
    # Page size = 1, support arbitrary KV lengths

    workspace = torch.empty(
        128 * 1024 * 1024,
        device="cuda",
        dtype=torch.uint8
    )

    wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace,
        kv_layout="NHD",
        use_tensor_cores=use_tensor_cores
    )

    indptr = torch.arange(
        0,
        (B + 1) * S,
        S,
        device="cuda",
        dtype=torch.int32
    )

    indices = torch.arange(
        B * S,
        device="cuda",
        dtype=torch.int32
    )

    last_page_len = torch.ones(
        B,
        device="cuda",
        dtype=torch.int32
    )

    wrapper.plan(
        indptr,
        indices,
        last_page_len,
        HQ,
        HKV,
        D,
        1,
        q_data_type=torch.float16,
        kv_data_type=torch.float16,
        sm_scale=0.125
    )

    q = Q.view(B, HQ, D)

    def convert(x):
        return (
            x.transpose(1, 2)
             .contiguous()
             .view(B * S, 1, HKV, D)
        )

    if native:
        k = convert(K)
        v = convert(V)

        def fn():
            return wrapper.run(
                q, (k, v)
            ).view(B, HQ, 1, D)

    else:
        def fn():
            k = convert(K)
            v = convert(V)

            return wrapper.run(
                q, (k, v)
            ).view(B, HQ, 1, D)

    return fn


@torch.no_grad()
def main():
    torch.manual_seed(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    flush_buffer = torch.empty(
        FLUSH_BYTES,
        device="cuda",
        dtype=torch.uint8
    )

    path = Path(
        "results/decode_attention/reference/"
        "decode_attention_reference_benchmark.csv"
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    methods = [
        ("torch_sdpa", None, None),
        ("flashinfer_cuda_native", False, True),
        ("flashinfer_cuda_bhsd", False, False),
        ("flashinfer_tensor_native", True, True),
        ("flashinfer_tensor_bhsd", True, False),
    ]

    fields = [
        "method",
        "batch",
        "q_heads",
        "kv_heads",
        "head_dim",
        "seq_len",
        "warm_event_us",
        "warm_graph_us",
        "cold_event_us",
        "max_abs_error",
        "status",
        "message"
    ]

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("FlashInfer:", flashinfer.__version__)

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for B in BATCH_SIZES:
            for S in SEQ_LENGTHS:

                Q, K, V = make_inputs(B, S)

                expected = reference(Q, K, V)

                for name, tc, native in methods:

                    row = {
                        "method": name,
                        "batch": B,
                        "q_heads": Q.size(1),
                        "kv_heads": K.size(1),
                        "head_dim": Q.size(-1),
                        "seq_len": S,
                        "status": "PASS",
                        "message": ""
                    }

                    fn = None

                    try:
                        if name == "torch_sdpa":

                            def fn():
                                return F.scaled_dot_product_attention(
                                    Q, K, V,
                                    dropout_p=0.0,
                                    is_causal=False,
                                    enable_gqa=True
                                )
                        else:
                            fn = make_flashinfer_fn(
                                Q, K, V,
                                use_tensor_cores=tc,
                                native=native
                            )

                        actual = fn()

                        torch.cuda.synchronize()

                        row["max_abs_error"] = (
                            actual.float()
                            - expected.float()
                        ).abs().max().item()

                        torch.testing.assert_close(
                            actual,
                            expected,
                            atol=2e-3,
                            rtol=5e-3
                        )

                        row["warm_event_us"] = (
                            benchmark_warm_event(fn)
                        )

                        row["warm_graph_us"] = (
                            benchmark_warm_graph(fn)
                        )

                        row["cold_event_us"] = (
                            benchmark_cold_event(
                                fn, flush_buffer
                            )
                        )

                        print(
                            f"PASS | {name:28s} | "
                            f"B={B} S={S:5d} | "
                            f"Event={row['warm_event_us']:.3f} | "
                            f"Graph={row['warm_graph_us']:.3f} | "
                            f"Cold={row['cold_event_us']:.3f}",
                            flush=True
                        )

                    except AssertionError as error:
                        row["status"] = "CORRECTNESS_FAIL"
                        row["message"] = str(error)

                    except Exception as error:
                        message = str(error)

                        if any(
                            x in message.lower()
                            for x in [
                                "illegal memory access",
                                "device-side assert",
                                "misaligned address"
                            ]
                        ):
                            raise

                        row["status"] = "ERROR"
                        row["message"] = message

                    finally:
                        fn = None

                    if row["status"] != "PASS":
                        print(
                            f"{row['status']} | {name} | "
                            f"B={B} S={S} | "
                            f"{row['message'][:300]}",
                            flush=True
                        )

                    writer.writerow(row)
                    file.flush()

    print("CSV:", path)
    print("========== REFERENCE BENCHMARK COMPLETE ==========")


if __name__ == "__main__":
    main()
