#include "minillm/cuda_context.h"
#include "minillm/cuda_check.h"
#include "minillm/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <type_traits>

using namespace minillm;

// 第一个 Kernel：加法
__global__ void addKernel(
    std::int32_t* data,
    int n
) {
    int index =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (index < n) {
        data[index] += 3;
    }
}

// 第二个 Kernel：乘法
__global__ void multiplyKernel(
    std::int32_t* data,
    int n
) {
    int index =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (index < n) {
        data[index] *= 2;
    }
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }

    std::cout << "[PASS] " << message << '\n';
}

template <typename Function>
void expectThrow(Function function, const char* message) {
    bool thrown = false;

    try {
        function();
    } catch (const std::exception&) {
        thrown = true;
    }

    require(thrown, message);
}

void testStreamOrder(
    const CudaContext& context,
    int n
) {
    Tensor host(
        {n},
        DType::INT32,
        Device::cpu()
    );

    auto* hostData =
        static_cast<std::int32_t*>(host.data());

    for (int i = 0; i < n; ++i) {
        hostData[i] = i;
    }

    Tensor gpu = host.to(context.device());

    auto* gpuData =
        static_cast<std::int32_t*>(gpu.data());

    constexpr int blockSize = 256;

    const int gridSize =
        (n + blockSize - 1) / blockSize;

    {
        ScopedCudaDevice guard(
            context.device().index()
        );

        // 两个 Kernel 提交到同一 Stream
        // 中间不进行同步
        addKernel<<<
            gridSize,
            blockSize,
            0,
            context.stream()
        >>>(gpuData, n);

        CUDA_CHECK(cudaGetLastError());

        multiplyKernel<<<
            gridSize,
            blockSize,
            0,
            context.stream()
        >>>(gpuData, n);

        CUDA_CHECK(cudaGetLastError());
    }

    // 数据回传前等待计算完成
    context.synchronize();

    Tensor result = gpu.to(Device::cpu());

    const auto* resultData =
        static_cast<const std::int32_t*>(result.data());

    for (int i = 0; i < n; ++i) {
        if (resultData[i] != (i + 3) * 2) {
            throw std::runtime_error(
                "CUDA stream execution order is incorrect"
            );
        }
    }

    std::cout
        << "[PASS] Stream execution order, n="
        << n << '\n';
}

int main() {
    static_assert(
        !std::is_copy_constructible_v<CudaContext>
    );

    static_assert(
        !std::is_move_constructible_v<CudaContext>
    );

    try {
        int previous = 0;

        CUDA_CHECK(cudaGetDevice(&previous));

        {
            CudaContext context(Device::cuda(0));

            require(
                context.device().isCUDA() &&
                context.device().index() == 0,
                "Context device"
            );

            require(
                context.stream() != nullptr,
                "Explicit CUDA stream"
            );

            unsigned int flags = 0;

            {
                ScopedCudaDevice guard(0);

                CUDA_CHECK(cudaStreamGetFlags(
                    context.stream(),
                    &flags
                ));
            }

            require(
                (flags & cudaStreamNonBlocking) != 0,
                "Non-blocking stream"
            );

            for (int n : {1, 256, 257, 1025}) {
                testStreamOrder(context, n);
            }

            // 验证不同 Context 拥有独立 Stream
            CudaContext second(Device::cuda(0));

            require(
                context.stream() != second.stream(),
                "Independent context streams"
            );

            testStreamOrder(second, 257);
        }

        int current = 0;

        CUDA_CHECK(cudaGetDevice(&current));

        require(
            current == previous,
            "Current device preserved"
        );

        // 不允许 CPU Context
        expectThrow([] {
            CudaContext invalid(Device::cpu());
        }, "Reject CPU context");

        // 不允许不存在的 GPU
        int count = 0;

        CUDA_CHECK(cudaGetDeviceCount(&count));

        expectThrow([&] {
            CudaContext invalid(Device::cuda(count));
        }, "Reject invalid CUDA device");

        std::cout
            << "[PASS] All CUDA context tests passed\n";

        return EXIT_SUCCESS;

    } catch (const std::exception& error) {
        std::cerr << "[FAIL] "
                  << error.what() << '\n';

        return EXIT_FAILURE;
    }
}
