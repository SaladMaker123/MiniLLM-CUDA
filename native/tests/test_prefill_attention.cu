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

// 随机数据填充
void fillRandom(
    Tensor& tensor,
    std::mt19937& generator,
    float scale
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

// Online Softmax 专项测试数据
float scoreValue(int64_t t)
{
    if (t < 64) return 0.0f;
    if (t < 128) return 4.0f;
    if (t < 192) return -2.0f;

    return 6.0f;
}

float valueValue(int64_t t)
{
    if (t < 64) return 1.0f;
    if (t < 128) return 3.0f;
    if (t < 192) return -2.0f;

    return 7.0f;
}

// 特殊输入构造
// mode 1：GQA 和 Batch 映射
// mode 2：因果掩码
// mode 3：Online Softmax
void fillSpecial(
    Tensor& Q,
    Tensor& K,
    Tensor& V,
    int mode
)
{
    const int64_t H_KV = K.shape()[1];
    const int64_t S = K.shape()[2];

    auto* q = static_cast<__half*>(Q.data());
    auto* k = static_cast<__half*>(K.data());
    auto* v = static_cast<__half*>(V.data());

    for (std::size_t i = 0;
         i < Q.numel();
         ++i)
    {
        float value =
            mode == 3 && i % 64 == 0
            ? 8.0f : 0.0f;

        q[i] = __float2half_rn(value);
    }

    for (std::size_t i = 0;
         i < K.numel();
         ++i)
    {
        int64_t t =
            (i / 64) % S;

        int64_t h =
            (i / (S * 64)) % H_KV;

        int64_t b =
            i / (H_KV * S * 64);

        float key = 0.0f;
        float value = 0.0f;

        if (mode == 1)
        {
            value = static_cast<float>(
                b * H_KV + h + 1
            );
        }
        else if (mode == 2)
        {
            value = static_cast<float>(
                2 * t + 1
            );
        }
        else
        {
            if (i % 64 == 0)
                key = scoreValue(t);

            value = valueValue(t);
        }

        k[i] = __float2half_rn(key);
        v[i] = __float2half_rn(value);
    }
}

// 独立检查特殊输入的数学结果
void checkSpecial(
    const Tensor& O,
    int64_t H_KV,
    bool causal,
    int mode
)
{
    const int64_t B = O.shape()[0];
    const int64_t H_Q = O.shape()[1];
    const int64_t S = O.shape()[2];

    const int64_t groupSize =
        H_Q / H_KV;

    const auto* o =
        static_cast<const __half*>(O.data());

    for (int64_t b = 0; b < B; ++b)
    {
        for (int64_t h = 0; h < H_Q; ++h)
        {
            for (int64_t t = 0; t < S; ++t)
            {
                float expected = 0.0f;

                if (mode == 1)
                {
                    expected = static_cast<float>(
                        b * H_KV +
                        h / groupSize + 1
                    );
                }
                else if (mode == 2)
                {
                    expected = static_cast<float>(
                        causal ? t + 1 : S
                    );
                }
                else
                {
                    int64_t end =
                        causal ? t + 1 : S;

                    double numerator = 0.0;
                    double denominator = 0.0;

                    for (int64_t j = 0;
                         j < end;
                         ++j)
                    {
                        double weight =
                            std::exp(scoreValue(j));

                        numerator +=
                            weight * valueValue(j);

                        denominator += weight;
                    }

                    expected = static_cast<float>(
                        numerator / denominator
                    );
                }

                for (int d = 0; d < 64; ++d)
                {
                    int64_t index =
                        ((b * H_Q + h) * S + t)
                        * 64 + d;

                    float actual =
                        __half2float(o[index]);

                    require(
                        std::isfinite(actual) &&
                        std::fabs(actual - expected)
                        <= 2e-3f +
                           2e-3f * std::fabs(expected),
                        "Special Attention result mismatch"
                    );
                }
            }
        }
    }
}

// 保存数值对照所需的 Tensor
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
        "Cannot open Tensor fixture"
    );

    file.write(
        static_cast<const char*>(tensor.data()),
        static_cast<std::streamsize>(
            tensor.nbytes()
        )
    );

    require(
        static_cast<bool>(file),
        "Cannot write Tensor fixture"
    );
}

// 执行单组 Prefill Attention 测试
void testPrefill(
    int64_t B,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S,
    bool causal,
    int mode,
    int scale,
    const CudaContext& context,
    const std::string& dumpDir,
    std::ofstream& manifest
)
{
    const Device dev = context.device();

    Tensor hostQ(
        {B, H_Q, S, 64},
        DType::FP16
    );

    Tensor hostK(
        {B, H_KV, S, 64},
        DType::FP16
    );

    Tensor hostV(
        {B, H_KV, S, 64},
        DType::FP16
    );

    if (mode == 0)
    {
        std::mt19937 generator(42);

        fillRandom(hostQ, generator, scale);
        fillRandom(hostK, generator, scale);
        fillRandom(hostV, generator, 1.0f);
    }
    else
    {
        fillSpecial(
            hostQ, hostK, hostV, mode
        );
    }

    Tensor Q = hostQ.to(dev);
    Tensor K = hostK.to(dev);
    Tensor V = hostV.to(dev);

    Tensor O(
        {B, H_Q, S, 64},
        DType::FP16,
        dev
    );

    const void* outputAddress = O.data();

    // 检查输出是否被完整覆盖
    CUDA_CHECK(
        cudaMemsetAsync(
            O.data(),
            0xff,
            O.nbytes(),
            context.stream()
        )
    );

    ops::prefillAttention(
        Q, K, V, O,
        causal,
        context
    );

    context.synchronize();

    require(
        O.data() == outputAddress,
        "Prefill output address changed"
    );

    Tensor hostO = O.to(Device::cpu());

    const auto* o =
        static_cast<const __half*>(hostO.data());

    for (std::size_t i = 0;
         i < hostO.numel();
         ++i)
    {
        require(
            std::isfinite(__half2float(o[i])),
            "Prefill output contains NaN or Inf"
        );
    }

    if (mode != 0)
    {
        checkSpecial(
            hostO, H_KV, causal, mode
        );
    }

    std::string name =
        "prefill_" +
        std::to_string(B) + "_" +
        std::to_string(H_Q) + "_" +
        std::to_string(H_KV) + "_" +
        std::to_string(S) + "_" +
        std::to_string(causal) + "_" +
        std::to_string(mode) + "_" +
        std::to_string(scale);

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
            << causal << " "
            << name << '\n';
    }

    std::cout
        << "[PASS] " << name
        << '\n';
}

// 非法参数检查
void testInvalid(
    const CudaContext& context
)
{
    Device dev = context.device();

    Tensor Q(
        {1,14,32,64},
        DType::FP16, dev
    );

    Tensor K(
        {1,2,32,64},
        DType::FP16, dev
    );

    Tensor V(
        {1,2,32,64},
        DType::FP16, dev
    );

    Tensor O(
        {1,14,32,64},
        DType::FP16, dev
    );

    Tensor cpuQ(
        {1,14,32,64},
        DType::FP16
    );

    Tensor floatQ(
        {1,14,32,64},
        DType::FP32, dev
    );

    Tensor wrongV(
        {1,2,31,64},
        DType::FP16, dev
    );

    Tensor wrongO(
        {1,14,31,64},
        DType::FP16, dev
    );

    Tensor wrongK(
        {1,2,31,64},
        DType::FP16, dev
    );

    Tensor invalidQ(
        {1,3,32,64},
        DType::FP16, dev
    );

    Tensor invalidO(
        {1,3,32,64},
        DType::FP16, dev
    );

    Tensor emptyQ(
        {1,14,0,64},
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

    Tensor emptyO(
        {1,14,0,64},
        DType::FP16, dev
    );

    Tensor dimQ(
        {1,14,32,32},
        DType::FP16, dev
    );

    Tensor dimO(
        {1,14,32,32},
        DType::FP16, dev
    );

    Tensor rankQ(
        {14,32,64},
        DType::FP16, dev
    );

    expectThrow([&]()
    {
        ops::prefillAttention(
            cpuQ,K,V,O,true,context
        );
    }, "Reject CPU input");

    expectThrow([&]()
    {
        ops::prefillAttention(
            floatQ,K,V,O,true,context
        );
    }, "Reject FP32 input");

    expectThrow([&]()
    {
        ops::prefillAttention(
            Q,K,wrongV,O,true,context
        );
    }, "Reject mismatched K/V shape");

    expectThrow([&]()
    {
        ops::prefillAttention(
            Q,K,V,wrongO,true,context
        );
    }, "Reject mismatched output");

    expectThrow([&]()
    {
        ops::prefillAttention(
            Q,wrongK,wrongV,O,true,context
        );
    }, "Reject unequal sequence lengths");

    expectThrow([&]()
    {
        ops::prefillAttention(
            invalidQ,K,V,invalidO,
            true,context
        );
    }, "Reject invalid GQA ratio");

    expectThrow([&]()
    {
        ops::prefillAttention(
            Q,K,V,Q,true,context
        );
    }, "Reject output alias");

    expectThrow([&]()
    {
        ops::prefillAttention(
            emptyQ,emptyK,emptyV,emptyO,
            true,context
        );
    }, "Reject empty sequence");

    expectThrow([&]()
    {
        ops::prefillAttention(
            dimQ,K,V,dimO,true,context
        );
    }, "Reject invalid head dimension");

    expectThrow([&]()
    {
        ops::prefillAttention(
            rankQ,K,V,O,true,context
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
            "Invalid test mode"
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
                "Cannot open manifest"
            );
        }

        std::set<
            std::tuple<
                int,int,int,int,bool,int,int
            >
        > tested;

        auto run = [&](
            int B,
            int HQ,
            int HKV,
            int S,
            bool causal,
            int pattern = 0,
            int scale = 1
        )
        {
            if (tested.emplace(
                B,HQ,HKV,S,
                causal,pattern,scale
            ).second)
            {
                testPrefill(
                    B,HQ,HKV,S,
                    causal,pattern,scale,
                    context,dumpDir,manifest
                );
            }
        };

        // 快速测试
        if (mode != "--special")
        {
            run(1,1,1,1,true);
            run(1,14,2,16,true);
            run(1,14,2,37,true);
            run(1,14,2,65,true);
            run(1,4,2,17,false);
        }

        // GQA、掩码与 Online Softmax 专项
        if (mode != "--quick")
        {
            run(2,14,2,8,false,1);

            run(1,14,2,4,true,2);
            run(1,14,2,4,false,2);

            run(1,14,2,193,true,3);
            run(1,14,2,193,false,3);

            run(1,14,2,384,true);
            run(2,14,2,37,true);
            run(1,14,2,33,false);

            testInvalid(context);
        }

        // 完整分派边界
        if (mode == "--full" ||
            mode == "--dump")
        {
            for (int S : {
                1,15,16,17,18,
                31,32,33,37,63,64,65,66,
                127,128,129,
                255,256,257,
                382,383,384,385,
                447,448,
                511,512,513,514,
                1024
            })
            {
                run(1,14,2,S,true);
            }

            // 非目标模型与多 Batch
            run(1,14,1,65,true);
            run(1,14,7,37,true);
            run(4,14,2,64,true);
            run(1,4,4,37,false);
            run(1,14,2,512,false);

            // 长序列
            run(1,14,2,2048,true);
            run(1,2,1,4097,true);
            run(1,2,1,4097,false);

            // 数值稳定性
            run(1,14,2,193,true,0,4);
            run(1,14,2,193,false,0,8);

            require(
                tested.size() == 49,
                "Missing Prefill test cases"
            );
        }

        std::cout
            << "[PASS] All native Prefill tests\n";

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
