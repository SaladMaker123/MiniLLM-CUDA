#include "minillm/tensor.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

using minillm::Tensor;
using minillm::Device;
using minillm::DType;

// 编译期所有权语义检查
static_assert(!std::is_copy_constructible_v<Tensor>);
static_assert(!std::is_copy_assignable_v<Tensor>);
static_assert(std::is_nothrow_move_constructible_v<Tensor>);
static_assert(std::is_nothrow_move_assignable_v<Tensor>);

static_assert(std::is_same_v<
    decltype(std::declval<const Tensor&>().data()),
    const void*
>);

void expect(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

// ============================================================
// 空 Tensor 测试
// ============================================================

void testEmptyTensor()
{
    Tensor empty;

    expect(empty.empty(), "Default Tensor is not empty");
    expect(empty.data() == nullptr, "Empty data mismatch");
    expect(empty.numel() == 0, "Empty numel mismatch");
    expect(empty.nbytes() == 0, "Empty bytes mismatch");
    expect(empty.ndim() == 0, "Empty rank mismatch");

    Tensor zero(
        {2, 0, 4},
        DType::FP16,
        Device::cuda(0)
    );

    expect(zero.empty(), "Zero-volume Tensor is not empty");
    expect(zero.numel() == 0, "Zero-volume numel mismatch");
    expect(zero.nbytes() == 0, "Zero-volume bytes mismatch");

    expect(
        zero.stride() ==
            std::vector<std::int64_t>{0, 4, 1},
        "Zero-volume stride mismatch"
    );

    std::cout << "[PASS] Empty and zero-volume Tensor\n";
}

// ============================================================
// CPU Tensor 测试
// ============================================================

void testCPUTensor()
{
    Tensor tensor(
        {3, 4},
        DType::FP32,
        Device::cpu()
    );

    expect(tensor.ndim() == 2, "CPU rank mismatch");
    expect(tensor.numel() == 12, "CPU numel mismatch");
    expect(tensor.nbytes() == 48, "CPU byte size mismatch");
    expect(tensor.device().isCPU(), "CPU device mismatch");
    expect(tensor.dtype() == DType::FP32,
           "CPU dtype mismatch");

    expect(
        tensor.shape() ==
            std::vector<std::int64_t>{3, 4},
        "CPU shape mismatch"
    );

    expect(
        tensor.stride() ==
            std::vector<std::int64_t>{4, 1},
        "CPU stride mismatch"
    );

    expect(tensor.isContiguous(),
           "CPU Tensor should be contiguous");

    // 检查实际内存是否可以保存数据
    std::vector<unsigned char> input(
        tensor.nbytes(),
        123
    );

    std::vector<unsigned char> output(
        tensor.nbytes(),
        0
    );

    std::memcpy(
        tensor.data(),
        input.data(),
        input.size()
    );

    std::memcpy(
        output.data(),
        tensor.data(),
        output.size()
    );

    expect(input == output, "CPU data mismatch");

    std::cout << "[PASS] CPU Tensor [3, 4]\n";
}

// ============================================================
// GPU Tensor 及模型布局测试
// ============================================================

void testGPUTensor()
{
    Tensor hidden(
        {1, 256, 896},
        DType::FP16,
        Device::cuda(0)
    );

    expect(hidden.numel() == 229376,
           "Hidden numel mismatch");

    expect(hidden.nbytes() == 458752,
           "Hidden bytes mismatch");

    expect(
        hidden.stride() ==
            std::vector<std::int64_t>{229376, 896, 1},
        "Hidden stride mismatch"
    );

    expect(hidden.device() == Device::cuda(0),
           "Hidden device mismatch");

    expect(hidden.isContiguous(),
           "Hidden Tensor should be contiguous");

    std::cout << "[PASS] Hidden Tensor [1, 256, 896]\n";

    Tensor q(
        {1, 14, 256, 64},
        DType::FP16,
        Device::cuda(0)
    );

    expect(q.numel() == 229376,
           "Q numel mismatch");

    expect(
        q.stride() ==
            std::vector<std::int64_t>{
                229376, 16384, 64, 1
            },
        "Q stride mismatch"
    );

    std::cout << "[PASS] Q Tensor [1, 14, 256, 64]\n";

    Tensor k(
        {1, 2, 256, 64},
        DType::FP16,
        Device::cuda(0)
    );

    expect(k.numel() == 32768,
           "K numel mismatch");

    expect(k.nbytes() == 65536,
           "K bytes mismatch");

    expect(
        k.stride() ==
            std::vector<std::int64_t>{
                32768, 16384, 64, 1
            },
        "K stride mismatch"
    );

    std::cout << "[PASS] K Tensor [1, 2, 256, 64]\n";

    Tensor data(
        {257},
        DType::INT32,
        Device::cuda(0)
    );

    std::vector<std::int32_t> input(257);
    std::vector<std::int32_t> output(257);

    for (std::size_t i = 0; i < input.size(); ++i)
    {
        input[i] = static_cast<std::int32_t>(i);
    }

    CUDA_CHECK(cudaMemcpy(
        data.data(),
        input.data(),
        data.nbytes(),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        output.data(),
        data.data(),
        data.nbytes(),
        cudaMemcpyDeviceToHost
    ));

    expect(input == output, "GPU Tensor data mismatch");

    std::cout << "[PASS] GPU Tensor data access\n";
}

// ============================================================
// 移动语义测试
// ============================================================

void testTensorMove()
{
    Tensor source(
        {2, 4},
        DType::FP32,
        Device::cuda(0)
    );

    float input[8] =
    {
        0, 1, 2, 3, 4, 5, 6, 7
    };

    CUDA_CHECK(cudaMemcpy(
        source.data(),
        input,
        source.nbytes(),
        cudaMemcpyHostToDevice
    ));

    void* original = source.data();

    Tensor moved(std::move(source));

    expect(source.empty(), "Move source not empty");
    expect(source.data() == nullptr, "Source data not null");
    expect(source.ndim() == 0, "Source shape not cleared");

    expect(moved.data() == original,
           "Move construction pointer mismatch");

    expect(moved.numel() == 8,
           "Move construction numel mismatch");

    expect(
        moved.shape() ==
            std::vector<std::int64_t>{2, 4},
        "Move construction shape mismatch"
    );

    expect(
        moved.stride() ==
            std::vector<std::int64_t>{4, 1},
        "Move construction stride mismatch"
    );

    Tensor target(
        {1024},
        DType::INT32,
        Device::cpu()
    );

    // GPU Tensor 的所有权转移给原 CPU Tensor
    target = std::move(moved);

    expect(moved.empty(), "Assignment source not empty");

    expect(target.data() == original,
           "Move assignment pointer mismatch");

    expect(target.device() == Device::cuda(0),
           "Move assignment device mismatch");

    expect(target.dtype() == DType::FP32,
           "Move assignment dtype mismatch");

    expect(target.numel() == 8,
           "Move assignment numel mismatch");

    float output[8] = {};

    CUDA_CHECK(cudaMemcpy(
        output,
        target.data(),
        target.nbytes(),
        cudaMemcpyDeviceToHost
    ));

    for (int i = 0; i < 8; ++i)
    {
        expect(output[i] == input[i],
               "Tensor data changed after move");
    }

    Tensor& alias = target;
    target = std::move(alias);

    expect(target.data() == original,
           "Self move changed Tensor pointer");

    expect(target.numel() == 8,
           "Self move changed Tensor numel");

    // 移动后的空 Tensor 可以重新使用
    source = Tensor(
        {4},
        DType::INT32,
        Device::cpu()
    );

    expect(source.numel() == 4,
           "Moved-from Tensor reuse failed");

    expect(source.nbytes() == 16,
           "Reused Tensor byte size mismatch");

    std::cout << "[PASS] Tensor move semantics\n";
}

// ============================================================
// 非法输入测试
// ============================================================

template <typename ExceptionType, typename Function>
void expectThrows(Function function, const char* message)
{
    bool rejected = false;

    try
    {
        function();
    }
    catch (const ExceptionType&)
    {
        rejected = true;
    }

    expect(rejected, message);
}

void testInvalidTensor()
{
    expectThrows<std::invalid_argument>(
        []
        {
            Tensor t(
                {},
                DType::FP32
            );
        },
        "Explicit empty shape was accepted"
    );

    expectThrows<std::invalid_argument>(
        []
        {
            Tensor t(
                {2, -1, 4},
                DType::FP32
            );
        },
        "Negative dimension was accepted"
    );

    expectThrows<std::invalid_argument>(
        []
        {
            Tensor t(
                {4},
                static_cast<DType>(999)
            );
        },
        "Invalid dtype was accepted"
    );

    expectThrows<std::overflow_error>(
        []
        {
            Tensor t(
                {
                    std::numeric_limits<
                        std::int64_t>::max(),
                    2
                },
                DType::FP16
            );
        },
        "Shape overflow was not detected"
    );

    expectThrows<std::overflow_error>(
        []
        {
            Tensor t(
                {
                    std::numeric_limits<
                        std::int64_t>::max()
                },
                DType::FP32
            );
        },
        "Byte size overflow was not detected"
    );

    int device_count = 0;

    CUDA_CHECK(cudaGetDeviceCount(&device_count));

    expectThrows<std::invalid_argument>(
        [device_count]
        {
            Tensor t(
                {4},
                DType::FP16,
                Device::cuda(device_count)
            );
        },
        "Invalid Tensor device was accepted"
    );

    std::cout << "[PASS] Invalid shape, dtype and device\n";
    std::cout << "[PASS] Shape and byte overflow checks\n";
}

} // namespace

int main()
{
    try
    {
        testEmptyTensor();
        testCPUTensor();
        testGPUTensor();
        testTensorMove();
        testInvalidTensor();

        std::cout << "[PASS] All Tensor tests\n";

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
