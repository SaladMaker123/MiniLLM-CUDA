#include "minillm/buffer.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

using minillm::Buffer;
using minillm::Device;

// 编译期检查所有权语义
static_assert(!std::is_copy_constructible_v<Buffer>);
static_assert(!std::is_copy_assignable_v<Buffer>);
static_assert(std::is_nothrow_move_constructible_v<Buffer>);
static_assert(std::is_nothrow_move_assignable_v<Buffer>);

static_assert(std::is_same_v<
    decltype(std::declval<const Buffer&>().data()),
    const void*
>);

// 运行时检查辅助函数
void expect(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

// ============================================================
// 空 Buffer 测试
// ============================================================

void testEmptyBuffer()
{
    Buffer a;
    Buffer b(0, Device::cpu());
    Buffer c(0, Device::cuda(0));

    expect(a.empty(), "Default buffer is not empty");
    expect(b.empty(), "Zero CPU buffer is not empty");
    expect(c.empty(), "Zero CUDA buffer is not empty");

    expect(a.bytes() == 0, "Default size mismatch");
    expect(b.bytes() == 0, "CPU zero size mismatch");
    expect(c.bytes() == 0, "CUDA zero size mismatch");

    expect(c.device() == Device::cuda(0),
           "Zero CUDA device mismatch");

    std::cout << "[PASS] Empty and zero-byte Buffer\n";
}

// ============================================================
// CPU Buffer 测试
// ============================================================

void testCPUBuffer()
{
    Buffer buffer(4096, Device::cpu());

    expect(!buffer.empty(), "CPU allocation failed");
    expect(buffer.bytes() == 4096, "CPU size mismatch");
    expect(buffer.device().isCPU(), "CPU device mismatch");

    auto* ptr = static_cast<unsigned char*>(
        buffer.data()
    );

    for (std::size_t i = 0; i < buffer.bytes(); ++i)
    {
        ptr[i] = static_cast<unsigned char>(i % 251);
    }

    for (std::size_t i = 0; i < buffer.bytes(); ++i)
    {
        expect(ptr[i] == i % 251,
               "CPU data mismatch");
    }

    std::cout << "[PASS] CPU allocation and data access\n";
}

// ============================================================
// GPU Buffer 测试
// ============================================================

void testGPUBuffer()
{
    const std::size_t sizes[] =
    {
        1, 256, 257, 4096, 65537
    };

    for (std::size_t bytes : sizes)
    {
        Buffer buffer(bytes, Device::cuda(0));

        expect(!buffer.empty(), "GPU allocation failed");
        expect(buffer.bytes() == bytes, "GPU size mismatch");
        expect(buffer.device() == Device::cuda(0),
               "GPU device mismatch");

        std::vector<unsigned char> input(bytes);
        std::vector<unsigned char> output(bytes);

        for (std::size_t i = 0; i < bytes; ++i)
        {
            input[i] = static_cast<unsigned char>(i % 251);
        }

        CUDA_CHECK(cudaMemcpy(
            buffer.data(),
            input.data(),
            bytes,
            cudaMemcpyHostToDevice
        ));

        CUDA_CHECK(cudaMemcpy(
            output.data(),
            buffer.data(),
            bytes,
            cudaMemcpyDeviceToHost
        ));

        expect(input == output, "GPU data mismatch");

        std::cout << "[PASS] GPU Buffer: "
                  << bytes << " bytes\n";
    }
}

// ============================================================
// 移动构造函数测试
// ============================================================

void testMoveConstruction()
{
    const Device devices[] =
    {
        Device::cpu(),
        Device::cuda(0)
    };

    for (const Device& device : devices)
    {
        Buffer source(4096, device);

        void* original_ptr = source.data();

        Buffer target(std::move(source));

        expect(source.empty(),
               "Moved-from buffer is not empty");

        expect(source.bytes() == 0,
               "Moved-from size is not zero");

        expect(source.device().isCPU(),
               "Moved-from device is not reset");

        expect(target.data() == original_ptr,
               "Move unexpectedly changed data address");

        expect(target.bytes() == 4096,
               "Move size mismatch");

        expect(target.device() == device,
               "Move device mismatch");

        std::cout << "[PASS] Move construction: "
                  << device.toString() << '\n';
    }
}

// ============================================================
// 移动赋值测试
// ============================================================

void testMoveAssignment()
{
    const Device devices[] =
    {
        Device::cpu(),
        Device::cuda(0)
    };

    for (const Device& src_device : devices)
    {
        for (const Device& dst_device : devices)
        {
            Buffer source(4096, src_device);
            Buffer target(8192, dst_device);

            std::vector<unsigned char> input(4096, 123);
            std::vector<unsigned char> output(4096, 0);

            if (src_device.isCPU())
            {
                std::memcpy(
                    source.data(),
                    input.data(),
                    input.size()
                );
            }
            else
            {
                CUDA_CHECK(cudaMemcpy(
                    source.data(),
                    input.data(),
                    input.size(),
                    cudaMemcpyHostToDevice
                ));
            }

            void* original_ptr = source.data();

            target = std::move(source);

            expect(source.empty(),
                   "Move assignment source not empty");

            expect(source.bytes() == 0,
                   "Move assignment source size mismatch");

            expect(source.device().isCPU(),
                   "Move assignment source device mismatch");

            expect(target.data() == original_ptr,
                   "Move assignment pointer mismatch");

            expect(target.bytes() == 4096,
                   "Move assignment size mismatch");

            expect(target.device() == src_device,
                   "Move assignment device mismatch");

            // 验证所有权转移后原始数据仍然完整
            if (target.device().isCPU())
            {
                std::memcpy(
                    output.data(),
                    target.data(),
                    output.size()
                );
            }
            else
            {
                CUDA_CHECK(cudaMemcpy(
                    output.data(),
                    target.data(),
                    output.size(),
                    cudaMemcpyDeviceToHost
                ));
            }

            expect(input == output,
                   "Data changed after move assignment");

            std::cout << "[PASS] Move assignment: "
                      << src_device.toString()
                      << " -> "
                      << dst_device.toString()
                      << '\n';
        }
    }
}

// ============================================================
// 自移动赋值测试
// ============================================================

void testSelfMove()
{
    Buffer buffer(1024, Device::cuda(0));

    void* original_ptr = buffer.data();

    Buffer& alias = buffer;

    buffer = std::move(alias);

    expect(buffer.data() == original_ptr,
           "Self move changed pointer");

    expect(buffer.bytes() == 1024,
           "Self move changed size");

    expect(buffer.device() == Device::cuda(0),
           "Self move changed device");

    std::cout << "[PASS] Self move assignment\n";
}

// ============================================================
// 重复释放与资源复用测试
// ============================================================

void testReset()
{
    Buffer buffer(4096, Device::cuda(0));

    buffer.reset();
    buffer.reset();

    expect(buffer.empty(), "Reset pointer mismatch");
    expect(buffer.bytes() == 0, "Reset size mismatch");
    expect(buffer.device().isCPU(), "Reset device mismatch");

    // 释放后的对象可以重新接管资源
    buffer = Buffer(128, Device::cpu());

    expect(!buffer.empty(), "Buffer reuse failed");
    expect(buffer.bytes() == 128, "Reuse size mismatch");

    std::cout << "[PASS] Reset and resource reuse\n";
}

// ============================================================
// 非法设备测试
// ============================================================

void testInvalidDevice()
{
    int count = 0;

    CUDA_CHECK(cudaGetDeviceCount(&count));

    const std::size_t sizes[] = {0, 16};

    for (std::size_t bytes : sizes)
    {
        bool rejected = false;

        try
        {
            Buffer invalid(
                bytes,
                Device::cuda(count)
            );
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }

        expect(rejected,
               "Invalid CUDA device was accepted");
    }

    std::cout << "[PASS] Invalid CUDA device\n";
}

} // namespace

int main()
{
    try
    {
        testEmptyBuffer();
        testCPUBuffer();
        testGPUBuffer();
        testMoveConstruction();
        testMoveAssignment();
        testSelfMove();
        testReset();
        testInvalidDevice();

        std::cout << "[PASS] All Buffer tests\n";

        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[FAIL] "
                  << e.what()
                  << '\n';

        return 1;
    }
}
