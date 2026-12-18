#include "minillm/cuda_check.h"
#include "minillm/smoke_test.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace minillm
{

namespace
{

// 临时显存删除器，正式 Buffer 类将在 TASK015 实现
struct DeviceDeleter
{
    void operator()(int* ptr) const noexcept
    {
        if (ptr != nullptr)
        {
            cudaError_t status = cudaFree(ptr);

            if (status != cudaSuccess)
            {
                std::fprintf(
                    stderr,
                    "cudaFree failed: %s\n",
                    cudaGetErrorString(status)
                );
            }
        }
    }
};

// 每个线程负责一个整数元素
__global__ void addOneKernel(
    int* data,
    int n)
{
    int idx = blockIdx.x * blockDim.x
            + threadIdx.x;

    if (idx < n)
    {
        data[idx] += 1;
    }
}

// 测试指定长度的数据
void runCase(int n)
{
    std::vector<int> input(n);
    std::vector<int> output(n);

    for (int i = 0; i < n; ++i)
    {
        input[i] = i;
    }

    const std::size_t bytes =
        static_cast<std::size_t>(n) * sizeof(int);

    // 申请显存
    void* raw_ptr = nullptr;

    CUDA_CHECK(cudaMalloc(&raw_ptr, bytes));

    // 使用 RAII 管理测试中的临时显存
    std::unique_ptr<int, DeviceDeleter> device_data(
        static_cast<int*>(raw_ptr)
    );

    // CPU -> GPU
    CUDA_CHECK(cudaMemcpy(
        device_data.get(),
        input.data(),
        bytes,
        cudaMemcpyHostToDevice
    ));

    constexpr int BLOCK_SIZE = 256;

    int grid_size =
        (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // 启动 CUDA Kernel
    addOneKernel<<<grid_size, BLOCK_SIZE>>>(
        device_data.get(),
        n
    );

    // 检查启动及执行错误
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // GPU -> CPU
    CUDA_CHECK(cudaMemcpy(
        output.data(),
        device_data.get(),
        bytes,
        cudaMemcpyDeviceToHost
    ));

    // 检查计算结果
    for (int i = 0; i < n; ++i)
    {
        if (output[i] != input[i] + 1)
        {
            throw std::runtime_error(
                "CUDA smoke test result mismatch"
            );
        }
    }

    // 正常路径显式检查资源释放结果
    CUDA_CHECK(cudaFree(device_data.release()));

    std::cout << "[PASS] CUDA case: n="
              << n << '\n';
}

} // namespace

void runCudaSmokeTest()
{
    int device = 0;

    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};

    CUDA_CHECK(cudaGetDeviceProperties(
        &prop,
        device
    ));

    std::cout << "GPU: " << prop.name << '\n';

    std::cout << "Compute capability: "
              << prop.major << "."
              << prop.minor << '\n';

    // 覆盖单元素、完整 Block、非对齐尾部和多 Block
    runCase(1);
    runCase(256);
    runCase(257);
    runCase(1024);

    std::cout << "[PASS] All CUDA smoke tests\n";
}

} // namespace minillm
