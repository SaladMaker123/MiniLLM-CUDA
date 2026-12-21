#include "minillm/operators.h"
#include "minillm/cuda_check.h"

#include <cuda_fp16.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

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

// 填充确定性输入
void fillInput(
    Tensor& tensor,
    int period,
    int bias,
    float divisor
)
{
    auto* ptr =
        static_cast<__half*>(tensor.data());

    for (std::size_t i = 0;
         i < tensor.numel();
         ++i)
    {
        float value =
            static_cast<float>(
                static_cast<int>(i % period) - bias
            ) / divisor;

        ptr[i] = __float2half_rn(value);
    }
}

// CPU 参考计算
void checkResult(
    const Tensor& Y,
    int64_t M,
    int64_t N,
    int64_t K
)
{
    const auto* y =
        static_cast<const __half*>(Y.data());

    float expected[17][31];

    // 输入具有周期性，可以复用参考计算结果
    for (int xp = 0; xp < 17; ++xp)
    {
        for (int wp = 0; wp < 31; ++wp)
        {
            int64_t sum = 0;

            for (int64_t k = 0; k < K; ++k)
            {
                int x =
                    static_cast<int>(
                        (xp + k) % 17
                    ) - 8;

                int w =
                    static_cast<int>(
                        (wp + k) % 31
                    ) - 15;

                sum += x * w;
            }

            expected[xp][wp] =
                __half2float(
                    __float2half_rn(
                        static_cast<float>(sum)
                        / 128.0f
                    )
                );
        }
    }

    for (int64_t m = 0; m < M; ++m)
    {
        const int xp =
            static_cast<int>((m * K) % 17);

        for (int64_t n = 0; n < N; ++n)
        {
            const int wp =
                static_cast<int>((n * K) % 31);

            float actual =
                __half2float(y[m * N + n]);

            require(
                std::isfinite(actual) &&
                actual == expected[xp][wp],
                "GEMM numerical mismatch"
            );
        }
    }
}

// 测试指定矩阵形状
void testGEMM(
    int64_t M,
    int64_t N,
    int64_t K,
    const CudaContext& context,
    const std::string& dumpDir,
    std::ofstream& manifest
)
{
    const Device dev = context.device();

    Tensor hostX({M, K}, DType::FP16);
    Tensor hostW({N, K}, DType::FP16);

    fillInput(hostX, 17, 8, 8.0f);
    fillInput(hostW, 31, 15, 16.0f);

    Tensor X = hostX.to(dev);
    Tensor W = hostW.to(dev);

    Tensor Y({M, N}, DType::FP16, dev);

    std::size_t bytes =
        ops::gemmWorkspaceBytes(M, N, K);

    Buffer workspace;

    if (bytes > 0)
        workspace = Buffer(bytes, dev);

    const void* outputAddress = Y.data();
    const void* workspaceAddress =
        workspace.data();

    // 检查 Kernel 是否完整覆盖输出和工作空间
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

    ops::gemm(
        X, W, Y,
        workspace,
        context
    );

    context.synchronize();

    require(
        Y.data() == outputAddress,
        "GEMM output address changed"
    );

    require(
        workspace.data() == workspaceAddress,
        "GEMM workspace address changed"
    );

    Tensor hostY = Y.to(Device::cpu());

    checkResult(hostY, M, N, K);

    if (!dumpDir.empty())
    {
        const std::string name =
            "gemm_" +
            std::to_string(M) + "_" +
            std::to_string(N) + "_" +
            std::to_string(K);

        std::ofstream file(
            dumpDir + "/" + name + ".bin",
            std::ios::binary
        );

        require(
            file.is_open(),
            "Cannot open GEMM fixture"
        );

        if (hostY.nbytes() > 0)
        {
            file.write(
                static_cast<const char*>(
                    hostY.data()
                ),
                static_cast<std::streamsize>(
                    hostY.nbytes()
                )
            );
        }

        require(
            static_cast<bool>(file),
            "Cannot write GEMM fixture"
        );

        manifest
            << M << " "
            << N << " "
            << K << " "
            << bytes << " "
            << name << '\n';
    }

    std::cout
        << "[PASS] GEMM M=" << M
        << ", N=" << N
        << ", K=" << K
        << ", workspace=" << bytes
        << " bytes\n";
}

// 检查 Workspace 大小计算
void testWorkspaceQuery()
{
    require(
        ops::gemmWorkspaceBytes(
            1, 128, 896
        ) == 0,
        "Unexpected workspace for non-split GEMM"
    );

    require(
        ops::gemmWorkspaceBytes(
            37, 128, 896
        ) == 8ULL * 37 * 128 * sizeof(float),
        "Incorrect Split-K workspace size"
    );

    require(
        ops::gemmWorkspaceBytes(
            16, 896, 4864
        ) == 16ULL * 16 * 896 * sizeof(float),
        "Incorrect Split16 workspace size"
    );

    require(
        ops::gemmWorkspaceBytes(
            192, 896, 896
        ) == 4ULL * 192 * 896 * sizeof(float),
        "Incorrect nearest-shape workspace size"
    );

    require(
        ops::gemmWorkspaceBytes(
            3, 9, 0
        ) == 0,
        "Unexpected workspace for empty K"
    );

    expectThrow([]()
    {
        ops::gemmWorkspaceBytes(-1, 128, 896);
    }, "Reject negative workspace dimensions");

    std::cout
        << "[PASS] Workspace size queries\n";
}

// 连续调用两个 GEMM，共享同一个 Workspace
void testWorkspaceReuse(
    const CudaContext& context
)
{
    const Device dev = context.device();

    constexpr int64_t N = 128;
    constexpr int64_t K = 896;

    Tensor hostW({N, K}, DType::FP16);
    Tensor hostX1({16, K}, DType::FP16);
    Tensor hostX2({37, K}, DType::FP16);

    fillInput(hostW, 31, 15, 16.0f);
    fillInput(hostX1, 17, 8, 8.0f);
    fillInput(hostX2, 17, 8, 8.0f);

    Tensor W = hostW.to(dev);
    Tensor X1 = hostX1.to(dev);
    Tensor X2 = hostX2.to(dev);

    Tensor Y1({16, N}, DType::FP16, dev);
    Tensor Y2({37, N}, DType::FP16, dev);

    // 申请较大的工作空间，供两次 GEMM 复用
    std::size_t bytes =
        ops::gemmWorkspaceBytes(37, N, K);

    Buffer workspace(bytes + 256, dev);

    const void* address = workspace.data();

    // 两次计算之间不执行同步
    ops::gemm(
        X1, W, Y1,
        workspace, context
    );

    ops::gemm(
        X2, W, Y2,
        workspace, context
    );

    context.synchronize();

    require(
        workspace.data() == address,
        "Workspace allocation changed"
    );

    Tensor hostY1 = Y1.to(Device::cpu());
    Tensor hostY2 = Y2.to(Device::cpu());

    checkResult(hostY1, 16, N, K);
    checkResult(hostY2, 37, N, K);

    std::cout
        << "[PASS] Consecutive GEMM workspace reuse\n";
}

// 非法输入检查
void testInvalid(
    const CudaContext& context
)
{
    const Device dev = context.device();

    Tensor X({16, 896}, DType::FP16, dev);
    Tensor W({128, 896}, DType::FP16, dev);
    Tensor Y({16, 128}, DType::FP16, dev);

    const std::size_t bytes =
        ops::gemmWorkspaceBytes(16, 128, 896);

    Buffer workspace(bytes, dev);
    Buffer tooSmall(bytes - 1, dev);
    Buffer cpuWorkspace(bytes);
    Buffer emptyWorkspace;

    Tensor wrongW(
        {128, 895}, DType::FP16, dev
    );

    Tensor wrongY(
        {16, 129}, DType::FP16, dev
    );

    Tensor floatX(
        {16, 896}, DType::FP32, dev
    );

    Tensor cpuX(
        {16, 896}, DType::FP16
    );

    Tensor rankX(
        {896}, DType::FP16, dev
    );

    Tensor squareW(
        {896, 896}, DType::FP16, dev
    );

    Tensor uninitialized;

    expectThrow([&]()
    {
        ops::gemm(
            X, W, Y, tooSmall, context
        );
    }, "Reject insufficient workspace");

    expectThrow([&]()
    {
        ops::gemm(
            X, W, Y, cpuWorkspace, context
        );
    }, "Reject CPU workspace");

    expectThrow([&]()
    {
        ops::gemm(
            X, W, Y, emptyWorkspace, context
        );
    }, "Reject missing workspace");

    expectThrow([&]()
    {
        ops::gemm(
            X, wrongW, Y, workspace, context
        );
    }, "Reject mismatched weight shape");

    expectThrow([&]()
    {
        ops::gemm(
            X, W, wrongY, workspace, context
        );
    }, "Reject mismatched output shape");

    expectThrow([&]()
    {
        ops::gemm(
            floatX, W, Y, workspace, context
        );
    }, "Reject FP32 input");

    expectThrow([&]()
    {
        ops::gemm(
            cpuX, W, Y, workspace, context
        );
    }, "Reject CPU input");

    expectThrow([&]()
    {
        ops::gemm(
            rankX, W, Y, workspace, context
        );
    }, "Reject invalid rank");

    expectThrow([&]()
    {
        ops::gemm(
            X, squareW, X, workspace, context
        );
    }, "Reject output alias");

    expectThrow([&]()
    {
        ops::gemm(
            uninitialized,
            W, Y, workspace, context
        );
    }, "Reject uninitialized Tensor");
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
            "Invalid GEMM test mode"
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

        // 避免重复测试相同形状
        std::set<
            std::tuple<int64_t, int64_t, int64_t>
        > tested;

        auto run = [&](
            int64_t M,
            int64_t N,
            int64_t K
        )
        {
            if (tested.emplace(M, N, K).second)
            {
                testGEMM(
                    M, N, K,
                    context,
                    dumpDir,
                    manifest
                );
            }
        };

        // 快速测试
        if (mode != "--special")
        {
            run(3, 5, 7);
            run(16, 128, 896);
            run(1, 896, 896);

            testWorkspaceQuery();
        }

        // 边界与专项测试
        if (mode != "--quick")
        {
            run(0, 33, 17);
            run(3, 0, 17);
            run(3, 9, 0);

            run(17, 33, 65);
            run(65, 67, 67);
            run(259, 37, 19);

            run(37, 896, 896);
            run(37, 128, 896);
            run(16, 896, 4864);

            testInvalid(context);
            testWorkspaceReuse(context);
        }

        // 全部 35 组原始调优形状
        if (mode == "--full" ||
            mode == "--dump")
        {
            for (int M :
                 {1, 16, 37, 64,
                  128, 256, 512, 1024})
            {
                run(M, 128, 896);
                run(M, 896, 896);
                run(M, 896, 4864);
                run(M, 4864, 896);
            }

            // LM Head
            for (int M : {1, 37, 128})
            {
                run(M, 151936, 896);
            }

            // 未精确命中分派表的形状
            run(20, 128, 896);
            run(192, 896, 896);

            require(
                tested.size() == 44,
                "Missing GEMM test shapes"
            );
        }

        std::cout
            << "[PASS] All native GEMM tests\n";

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
