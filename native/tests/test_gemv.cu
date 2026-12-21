#include "minillm/operators.h"
#include "minillm/cuda_check.h"

#include <cuda_fp16.h>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace minillm;

// 检查测试条件
void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

// 检查非法参数是否被拒绝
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

// 填充确定性输入数据
void fillWeight(Tensor& W)
{
    auto* ptr = static_cast<__half*>(W.data());

    for (std::size_t i = 0; i < W.numel(); ++i)
    {
        float value =
            static_cast<float>(
                static_cast<int>(i % 31) - 15
            ) / 16.0f;

        ptr[i] = __float2half_rn(value);
    }
}

void fillVector(Tensor& X)
{
    auto* ptr = static_cast<__half*>(X.data());

    for (std::size_t i = 0; i < X.numel(); ++i)
    {
        float value =
            static_cast<float>(
                static_cast<int>(i % 17) - 8
            ) / 8.0f;

        ptr[i] = __float2half_rn(value);
    }
}

// 计算 CPU 参考结果
void checkResult(
    const Tensor& Y,
    int64_t N,
    int64_t K
)
{
    const auto* y =
        static_cast<const __half*>(Y.data());

    // 权重数据以31个元素为一个周期
    float expected[31];

    for (int phase = 0; phase < 31; ++phase)
    {
        int64_t sum = 0;

        for (int64_t k = 0; k < K; ++k)
        {
            int w =
                static_cast<int>(
                    (phase + k) % 31
                ) - 15;

            int x =
                static_cast<int>(k % 17) - 8;

            sum += w * x;
        }

        expected[phase] =
            __half2float(
                __float2half_rn(
                    static_cast<float>(sum) / 128.0f
                )
            );
    }

    for (int64_t row = 0; row < N; ++row)
    {
        int phase =
            static_cast<int>((row * K) % 31);

        float actual = __half2float(y[row]);

        require(
            std::isfinite(actual) &&
            actual == expected[phase],
            "GEMV numerical mismatch"
        );
    }
}

// 测试指定矩阵形状
void testGEMV(
    int64_t N,
    int64_t K,
    const CudaContext& context,
    const std::string& dumpDir,
    std::ofstream& manifest
)
{
    Tensor hostW({N, K}, DType::FP16);
    Tensor hostX({K}, DType::FP16);

    fillWeight(hostW);
    fillVector(hostX);

    Tensor W = hostW.to(context.device());
    Tensor X = hostX.to(context.device());

    Tensor Y(
        {N},
        DType::FP16,
        context.device()
    );

    const void* originalAddress = Y.data();

    // 先填充无效数值，检查输出是否完整覆盖
    if (Y.nbytes() > 0)
    {
        CUDA_CHECK(
            cudaMemsetAsync(
                Y.data(),
                0xff,
                Y.nbytes(),
                context.stream()
            )
        );
    }

    ops::gemv(W, X, Y, context);

    context.synchronize();

    require(
        Y.data() == originalAddress,
        "GEMV output address changed"
    );

    Tensor hostY = Y.to(Device::cpu());

    checkResult(hostY, N, K);

    if (!dumpDir.empty())
    {
        std::string name =
            "gemv_" + std::to_string(N) +
            "_" + std::to_string(K);

        std::ofstream file(
            dumpDir + "/" + name + ".bin",
            std::ios::binary
        );

        require(
            file.is_open(),
            "Cannot open fixture file"
        );

        if (hostY.nbytes() > 0)
        {
            file.write(
                static_cast<const char*>(hostY.data()),
                static_cast<std::streamsize>(
                    hostY.nbytes()
                )
            );
        }

        require(
            static_cast<bool>(file),
            "Cannot write fixture"
        );

        manifest << N << " "
                 << K << " "
                 << name << '\n';
    }

    std::cout
        << "[PASS] GEMV N="
        << N
        << ", K="
        << K
        << '\n';
}

// 检查非法输入
void testInvalid(const CudaContext& context)
{
    Device dev = context.device();

    Tensor W({16, 32}, DType::FP16, dev);
    Tensor X({32}, DType::FP16, dev);
    Tensor Y({16}, DType::FP16, dev);

    Tensor wrongX({31}, DType::FP16, dev);
    Tensor wrongY({17}, DType::FP16, dev);

    Tensor cpuX({32}, DType::FP16);
    Tensor floatX({32}, DType::FP32, dev);

    Tensor rankX({1, 32}, DType::FP16, dev);

    Tensor squareW({32, 32}, DType::FP16, dev);
    Tensor emptyTensor;

    expectThrow([&]()
    {
        ops::gemv(W, wrongX, Y, context);
    }, "Reject mismatched input shape");

    expectThrow([&]()
    {
        ops::gemv(W, X, wrongY, context);
    }, "Reject mismatched output shape");

    expectThrow([&]()
    {
        ops::gemv(W, cpuX, Y, context);
    }, "Reject CPU input");

    expectThrow([&]()
    {
        ops::gemv(W, floatX, Y, context);
    }, "Reject FP32 input");

    expectThrow([&]()
    {
        ops::gemv(W, rankX, Y, context);
    }, "Reject invalid rank");

    expectThrow([&]()
    {
        ops::gemv(squareW, X, X, context);
    }, "Reject output alias");

    expectThrow([&]()
    {
        ops::gemv(W, emptyTensor, Y, context);
    }, "Reject uninitialized Tensor");
}

int main(int argc, char** argv)
{
    try
    {
        CudaContext context(Device::cuda(0));

        const std::string mode =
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

        // 快速测试
        if (mode != "--special")
        {
            testGEMV(1, 1, context,
                     dumpDir, manifest);

            testGEMV(128, 896, context,
                     dumpDir, manifest);

            testGEMV(128, 4096, context,
                     dumpDir, manifest);

            testGEMV(896, 896, context,
                     dumpDir, manifest);

            testGEMV(64, 1024, context,
                     dumpDir, manifest);
        }

        // 边界与特殊分派测试
        if (mode != "--quick")
        {
            testGEMV(0, 896, context,
                     dumpDir, manifest);

            testGEMV(17, 0, context,
                     dumpDir, manifest);

            testGEMV(17, 33, context,
                     dumpDir, manifest);

            testGEMV(17, 18, context,
                     dumpDir, manifest);

            testGEMV(17, 20, context,
                     dumpDir, manifest);

            testGEMV(2049, 896, context,
                     dumpDir, manifest);

            testGEMV(3073, 896, context,
                     dumpDir, manifest);

            testGEMV(257, 4096, context,
                     dumpDir, manifest);

            testGEMV(321, 4096, context,
                     dumpDir, manifest);

            testInvalid(context);
        }

        // 完整模型形状与大规模测试
        if (mode == "--full" ||
            mode == "--dump")
        {
            testGEMV(896, 4864, context,
                     dumpDir, manifest);

            testGEMV(4864, 896, context,
                     dumpDir, manifest);

            testGEMV(151936, 896, context,
                     dumpDir, manifest);

            testGEMV(64, 1536, context,
                     dumpDir, manifest);

            testGEMV(1025, 1536, context,
                     dumpDir, manifest);

            testGEMV(2049, 2048, context,
                     dumpDir, manifest);

            testGEMV(32768, 32, context,
                     dumpDir, manifest);
        }

        std::cout
            << "[PASS] All native GEMV tests\n";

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
