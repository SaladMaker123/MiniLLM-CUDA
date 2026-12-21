#include "minillm/operators.h"
#include "minillm/cuda_check.h"

#include <cuda_fp16.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

using namespace minillm;

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template<typename F>
void expectThrow(F fn, const char* message)
{
    bool thrown = false;

    try
    {
        fn();
    }
    catch (const std::invalid_argument&)
    {
        thrown = true;
    }

    require(thrown, message);

    std::cout << "[PASS] " << message << '\n';
}

// 随机输入数据
void fillRandom(
    Tensor& tensor,
    std::mt19937& generator,
    float scale = 1.0f
)
{
    std::normal_distribution<float> dist(
        0.0f, 1.0f
    );

    auto* ptr =
        static_cast<__half*>(tensor.data());

    for (std::size_t i = 0;
         i < tensor.numel();
         ++i)
    {
        ptr[i] = __float2half_rn(
            dist(generator) * scale
        );
    }
}

// 填充固定数值
void fillConstant(
    Tensor& tensor,
    float value
)
{
    auto* ptr =
        static_cast<__half*>(tensor.data());

    for (std::size_t i = 0;
         i < tensor.numel();
         ++i)
    {
        ptr[i] = __float2half_rn(value);
    }
}

// 根据 KV Head 填充不同常量
void fillMapping(
    Tensor& V,
    int offset = 0
)
{
    const int64_t H_KV = V.shape()[1];
    const int64_t S = V.shape()[2];

    auto* ptr =
        static_cast<__half*>(V.data());

    for (std::size_t i = 0;
         i < V.numel();
         ++i)
    {
        const int64_t b =
            i / (H_KV * S * 64);

        const int64_t h =
            (i / (S * 64)) % H_KV;

        ptr[i] = __float2half_rn(
            static_cast<float>(
                b * H_KV + h + 1 + offset
            )
        );
    }
}

// 构造跨 Split-KV 的不同 Score
float scoreValue(int64_t t)
{
    switch ((t / 64) % 4)
    {
        case 0: return 0.0f;
        case 1: return 4.0f;
        case 2: return -2.0f;
        default: return 6.0f;
    }
}

float valueValue(int64_t t)
{
    switch ((t / 64) % 4)
    {
        case 0: return 1.0f;
        case 1: return 3.0f;
        case 2: return -2.0f;
        default: return 7.0f;
    }
}

// 构造不同类型的测试输入
void makeInputs(
    Tensor& Q,
    Tensor& K,
    Tensor& V,
    int mode
)
{
    std::mt19937 generator(42);

    // GQA 映射测试
    if (mode == 1)
    {
        fillConstant(Q, 0.0f);
        fillConstant(K, 0.0f);
        fillMapping(V);

        return;
    }

    // Online Softmax 测试
    if (mode == 2)
    {
        auto* q =
            static_cast<__half*>(Q.data());

        auto* k =
            static_cast<__half*>(K.data());

        auto* v =
            static_cast<__half*>(V.data());

        const int64_t S = K.shape()[2];

        for (std::size_t i = 0;
             i < Q.numel();
             ++i)
        {
            q[i] = __float2half_rn(
                i % 64 == 0 ? 8.0f : 0.0f
            );
        }

        for (std::size_t i = 0;
             i < K.numel();
             ++i)
        {
            int64_t t =
                (i / 64) % S;

            k[i] = __float2half_rn(
                i % 64 == 0
                ? scoreValue(t)
                : 0.0f
            );

            v[i] = __float2half_rn(
                valueValue(t)
            );
        }

        return;
    }

    // 大小不同的 logits
    float scale = 1.0f;

    if (mode == 4)
        scale = 10.0f;

    if (mode == 5)
        scale = 0.001f;

    fillRandom(Q, generator, scale);
    fillRandom(K, generator, scale);
    fillRandom(V, generator);

    // 全零 V
    if (mode == 3)
        fillConstant(V, 0.0f);
}

// GQA 结果检查
void checkMapping(
    const Tensor& O,
    int64_t H_KV,
    int offset = 0
)
{
    const int64_t B = O.shape()[0];
    const int64_t H_Q = O.shape()[1];

    const int64_t group =
        H_Q / H_KV;

    const auto* ptr =
        static_cast<const __half*>(O.data());

    for (int64_t b = 0; b < B; ++b)
    {
        for (int64_t h = 0; h < H_Q; ++h)
        {
            float expected =
                static_cast<float>(
                    b * H_KV +
                    h / group + 1 + offset
                );

            for (int d = 0; d < 64; ++d)
            {
                const int64_t index =
                    (b * H_Q + h) * 64 + d;

                float actual =
                    __half2float(ptr[index]);

                require(
                    std::fabs(actual - expected)
                    <= 2e-3f +
                       5e-3f * std::fabs(expected),
                    "Decode GQA mapping mismatch"
                );
            }
        }
    }
}

// 特殊输入直接计算参考结果
void checkSpecial(
    const Tensor& O,
    int64_t H_KV,
    int64_t S,
    int mode
)
{
    if (mode == 1)
    {
        checkMapping(O, H_KV);

        return;
    }

    const auto* ptr =
        static_cast<const __half*>(O.data());

    if (mode == 2)
    {
        double numerator = 0.0;
        double denominator = 0.0;

        for (int64_t t = 0; t < S; ++t)
        {
            double weight =
                std::exp(scoreValue(t));

            numerator += weight * valueValue(t);
            denominator += weight;
        }

        float expected =
            static_cast<float>(
                numerator / denominator
            );

        for (std::size_t i = 0;
             i < O.numel();
             ++i)
        {
            float actual =
                __half2float(ptr[i]);

            require(
                std::fabs(actual - expected)
                <= 2e-3f +
                   5e-3f * std::fabs(expected),
                "Decode Online Softmax mismatch"
            );
        }
    }
    else if (mode == 3)
    {
        for (std::size_t i = 0;
             i < O.numel();
             ++i)
        {
            require(
                __half2float(ptr[i]) == 0.0f,
                "Decode zero V mismatch"
            );
        }
    }
}

// 保存测试数据
void saveTensor(
    const Tensor& tensor,
    const std::string& path
)
{
    std::ofstream file(
        path, std::ios::binary
    );

    require(
        file.is_open(),
        "Cannot create Decode fixture"
    );

    file.write(
        static_cast<const char*>(tensor.data()),
        static_cast<std::streamsize>(
            tensor.nbytes()
        )
    );

    require(
        static_cast<bool>(file),
        "Cannot write Decode fixture"
    );
}

// 执行单组 Decode Attention 测试
void testDecode(
    int64_t B,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S,
    int mode,
    const CudaContext& context,
    const std::string& dumpDir,
    std::ofstream& manifest
)
{
    Device dev = context.device();

    Tensor hostQ(
        {B,H_Q,1,64},
        DType::FP16
    );

    Tensor hostK(
        {B,H_KV,S,64},
        DType::FP16
    );

    Tensor hostV(
        {B,H_KV,S,64},
        DType::FP16
    );

    makeInputs(
        hostQ, hostK, hostV, mode
    );

    Tensor Q = hostQ.to(dev);
    Tensor K = hostK.to(dev);
    Tensor V = hostV.to(dev);

    Tensor O(
        {B,H_Q,1,64},
        DType::FP16, dev
    );

    std::size_t bytes =
        ops::decodeAttentionWorkspaceBytes(
            B,H_Q,H_KV,S
        );

    Buffer workspace;

    if (bytes > 0)
        workspace = Buffer(bytes, dev);

    const void* outputAddress = O.data();

    const void* workspaceAddress =
        workspace.data();

    // 使用无效值初始化，检查结果覆盖
    CUDA_CHECK(
        cudaMemsetAsync(
            O.data(),
            0xff,
            O.nbytes(),
            context.stream()
        )
    );

    if (bytes > 0)
    {
        CUDA_CHECK(
            cudaMemsetAsync(
                workspace.data(),
                0xff,
                bytes,
                context.stream()
            )
        );
    }

    ops::decodeAttention(
        Q,K,V,O,
        workspace,
        context
    );

    context.synchronize();

    require(
        O.data() == outputAddress,
        "Decode output address changed"
    );

    require(
        workspace.data() == workspaceAddress,
        "Decode workspace address changed"
    );

    Tensor hostO =
        O.to(Device::cpu());

    const auto* ptr =
        static_cast<const __half*>(hostO.data());

    for (std::size_t i = 0;
         i < hostO.numel();
         ++i)
    {
        require(
            std::isfinite(__half2float(ptr[i])),
            "Decode output contains NaN or Inf"
        );
    }

    checkSpecial(
        hostO, H_KV, S, mode
    );

    const std::string name =
        "decode_" +
        std::to_string(B) + "_" +
        std::to_string(H_Q) + "_" +
        std::to_string(H_KV) + "_" +
        std::to_string(S) + "_" +
        std::to_string(mode);

    if (!dumpDir.empty())
    {
        std::string base =
            dumpDir + "/" + name;

        saveTensor(hostQ, base + "_q.bin");
        saveTensor(hostK, base + "_k.bin");
        saveTensor(hostV, base + "_v.bin");
        saveTensor(hostO, base + "_o.bin");

        manifest
            << B << " "
            << H_Q << " "
            << H_KV << " "
            << S << " "
            << bytes << " "
            << name << '\n';
    }

    std::cout
        << "[PASS] " << name
        << ", workspace="
        << bytes
        << " bytes\n";
}

// Workspace 大小检查
void testWorkspaceQuery()
{
    auto bytes = [](
        int B,
        int HQ,
        int HKV,
        int S
    )
    {
        return ops::decodeAttentionWorkspaceBytes(
            B,HQ,HKV,S
        );
    };

    auto expected = [](
        int B,
        int HQ,
        int splits
    )
    {
        return
            static_cast<std::size_t>(B) *
            HQ * splits * 66 * sizeof(float);
    };

    require(
        bytes(1,14,2,32) == 0,
        "V2 workspace must be zero"
    );

    require(
        bytes(1,14,2,33) ==
        expected(1,14,16),
        "Incorrect V3 workspace"
    );

    require(
        bytes(1,14,2,257) ==
        expected(1,14,32),
        "Incorrect Tune32 workspace"
    );

    require(
        bytes(1,14,2,2048) ==
        expected(1,14,64),
        "Incorrect V6 workspace"
    );

    require(
        bytes(1,14,2,4097) ==
        expected(1,14,128),
        "Incorrect Tune128 workspace"
    );

    require(
        bytes(2,14,2,48) == 0,
        "Incorrect Batch2 V2 workspace"
    );

    require(
        bytes(2,14,2,513) ==
        expected(2,14,32),
        "Incorrect Batch2 Tune workspace"
    );

    require(
        bytes(4,14,2,1025) ==
        expected(4,14,32),
        "Incorrect Batch4 Tune workspace"
    );

    require(
        bytes(3,14,2,513) ==
        expected(3,14,16),
        "Incorrect fallback workspace"
    );

    expectThrow([&]()
    {
        bytes(1,14,2,0);
    }, "Reject zero sequence length");

    expectThrow([&]()
    {
        bytes(1,13,2,33);
    }, "Reject invalid workspace GQA ratio");

    std::cout
        << "[PASS] Decode workspace queries\n";
}

// 同一个 Workspace 连续执行 V3 与 Tune
void testWorkspaceReuse(
    const CudaContext& context
)
{
    Device dev = context.device();

    Tensor hQ({1,14,1,64}, DType::FP16);

    Tensor hK1({1,2,33,64}, DType::FP16);
    Tensor hV1({1,2,33,64}, DType::FP16);

    Tensor hK2({1,2,257,64}, DType::FP16);
    Tensor hV2({1,2,257,64}, DType::FP16);

    fillConstant(hQ, 0.0f);

    fillConstant(hK1, 0.0f);
    fillConstant(hK2, 0.0f);

    fillMapping(hV1, 0);
    fillMapping(hV2, 1);

    Tensor Q = hQ.to(dev);

    Tensor K1 = hK1.to(dev);
    Tensor V1 = hV1.to(dev);

    Tensor K2 = hK2.to(dev);
    Tensor V2 = hV2.to(dev);

    Tensor O1(
        {1,14,1,64},
        DType::FP16, dev
    );

    Tensor O2(
        {1,14,1,64},
        DType::FP16, dev
    );

    const std::size_t bytes =
        ops::decodeAttentionWorkspaceBytes(
            1,14,2,257
        );

    Buffer workspace(bytes + 256, dev);

    const void* address =
        workspace.data();

    // 不在两次计算之间执行同步
    ops::decodeAttention(
        Q,K1,V1,O1,
        workspace,context
    );

    ops::decodeAttention(
        Q,K2,V2,O2,
        workspace,context
    );

    context.synchronize();

    require(
        workspace.data() == address,
        "Decode workspace allocation changed"
    );

    Tensor hostO1 =
        O1.to(Device::cpu());

    Tensor hostO2 =
        O2.to(Device::cpu());

    checkMapping(hostO1,2,0);
    checkMapping(hostO2,2,1);

    std::cout
        << "[PASS] V3 and Tune workspace reuse\n";
}

// 非法输入检查
void testInvalid(
    const CudaContext& context
)
{
    Device dev = context.device();

    Tensor Q(
        {1,14,1,64},
        DType::FP16, dev
    );

    Tensor K(
        {1,2,33,64},
        DType::FP16, dev
    );

    Tensor V(
        {1,2,33,64},
        DType::FP16, dev
    );

    Tensor O(
        {1,14,1,64},
        DType::FP16, dev
    );

    const std::size_t bytes =
        ops::decodeAttentionWorkspaceBytes(
            1,14,2,33
        );

    Buffer workspace(bytes, dev);
    Buffer smallWorkspace(bytes - 1, dev);
    Buffer cpuWorkspace(bytes);
    Buffer emptyWorkspace;

    Tensor wrongV(
        {1,2,32,64},
        DType::FP16, dev
    );

    Tensor longQ(
        {1,14,2,64},
        DType::FP16, dev
    );

    Tensor longO(
        {1,14,2,64},
        DType::FP16, dev
    );

    Tensor cpuQ(
        {1,14,1,64},
        DType::FP16
    );

    Tensor floatQ(
        {1,14,1,64},
        DType::FP32, dev
    );

    Tensor badQ(
        {1,13,1,64},
        DType::FP16, dev
    );

    Tensor badO(
        {1,13,1,64},
        DType::FP16, dev
    );

    Tensor emptyK(
        {1,2,0,64},
        DType::FP16, dev
    );

    Tensor emptyV(
        {1,2,0,64},
        DType::FP16, dev
    );

    Tensor dimQ(
        {1,14,1,32},
        DType::FP16, dev
    );

    Tensor dimO(
        {1,14,1,32},
        DType::FP16, dev
    );

    Tensor rankQ(
        {14,1,64},
        DType::FP16, dev
    );

    expectThrow([&]()
    {
        ops::decodeAttention(
            Q,K,V,O,
            smallWorkspace,context
        );
    }, "Reject insufficient workspace");

    expectThrow([&]()
    {
        ops::decodeAttention(
            Q,K,V,O,
            cpuWorkspace,context
        );
    }, "Reject CPU workspace");

    expectThrow([&]()
    {
        ops::decodeAttention(
            Q,K,V,O,
            emptyWorkspace,context
        );
    }, "Reject missing workspace");

    expectThrow([&]()
    {
        ops::decodeAttention(
            Q,K,wrongV,O,
            workspace,context
        );
    }, "Reject mismatched K/V shape");

    expectThrow([&]()
    {
        ops::decodeAttention(
            longQ,K,V,longO,
            workspace,context
        );
    }, "Reject Q sequence length greater than one");

    expectThrow([&]()
    {
        ops::decodeAttention(
            cpuQ,K,V,O,
            workspace,context
        );
    }, "Reject CPU input");

    expectThrow([&]()
    {
        ops::decodeAttention(
            floatQ,K,V,O,
            workspace,context
        );
    }, "Reject FP32 input");

    expectThrow([&]()
    {
        ops::decodeAttention(
            badQ,K,V,badO,
            workspace,context
        );
    }, "Reject invalid GQA ratio");

    expectThrow([&]()
    {
        ops::decodeAttention(
            Q,K,V,Q,
            workspace,context
        );
    }, "Reject output alias");

    expectThrow([&]()
    {
        ops::decodeAttention(
            Q,emptyK,emptyV,O,
            workspace,context
        );
    }, "Reject empty KV cache");

    expectThrow([&]()
    {
        ops::decodeAttention(
            dimQ,K,V,dimO,
            workspace,context
        );
    }, "Reject invalid head dimension");

    expectThrow([&]()
    {
        ops::decodeAttention(
            rankQ,K,V,O,
            workspace,context
        );
    }, "Reject invalid rank");
}

int main(int argc, char** argv)
{
    try
    {
        CudaContext context(Device::cuda(0));

        std::string mode =
            argc > 1 ? argv[1] : "--full";

        require(
            mode == "--full" ||
            mode == "--quick" ||
            mode == "--special" ||
            mode == "--dump",
            "Invalid Decode test mode"
        );

        std::string dumpDir;
        std::ofstream manifest;

        if (mode == "--dump")
        {
            require(
                argc == 3,
                "Missing dump directory"
            );

            dumpDir = argv[2];

            manifest.open(
                dumpDir + "/manifest.txt"
            );

            require(
                manifest.is_open(),
                "Cannot open Decode manifest"
            );
        }

        std::set<
            std::tuple<int,int,int,int,int>
        > tested;

        auto run = [&](
            int B,
            int HQ,
            int HKV,
            int S,
            int pattern = 0
        )
        {
            if (tested.emplace(
                B,HQ,HKV,S,pattern
            ).second)
            {
                testDecode(
                    B,HQ,HKV,S,pattern,
                    context,dumpDir,manifest
                );
            }
        };

        // 所有主要分派路径
        if (mode != "--special")
        {
            run(1,14,2,1);
            run(1,14,2,32);
            run(1,14,2,33);
            run(1,14,2,257);
            run(1,14,2,2048);

            testWorkspaceQuery();
        }

        // 专项测试
        if (mode != "--quick")
        {
            run(2,14,2,49);
            run(4,14,2,49);
            run(1,14,2,4097);
            run(1,14,2,4161);
            run(1,8,1,65);

            // GQA 映射
            run(2,14,2,33,1);
            run(4,14,2,49,1);

            // Online Softmax
            run(1,14,2,257,2);
            run(1,14,2,4097,2);

            // 全零 V
            run(1,14,2,33,3);

            testWorkspaceReuse(context);
            testInvalid(context);
        }

        if (mode == "--full" ||
            mode == "--dump")
        {
            // 原版三种 Batch、30 个分派边界
            for (int B : {1,2,4})
            {
                for (int S : {
                    1,
                    31,32,33,
                    47,48,49,
                    255,256,257,
                    511,512,513,
                    1023,1024,1025,
                    2047,2048,2049,
                    3071,3072,3073,
                    4095,4096,4097,
                    4160,4161,
                    8191,8192,8193
                })
                {
                    run(B,14,2,S);
                }
            }

            // MHA、其他 GQA 分组及 Batch
            run(1,1,1,7);
            run(1,8,8,33);
            run(1,8,1,65);
            run(2,12,3,257);
            run(3,14,2,513);
            run(4,4,2,4097);
            run(1,16,1,257);

            // 数值稳定性
            run(1,14,2,33,4);
            run(1,14,2,4097,4);
            run(2,14,2,257,5);

            require(
                tested.size() == 105,
                "Missing Decode test cases"
            );
        }

        std::cout
            << "[PASS] All native Decode tests\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr
            << "[FAIL] "
            << error.what()
            << '\n';

        return 1;
    }
}
