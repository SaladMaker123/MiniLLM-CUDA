#include "minillm/tensor.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace minillm;

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << '\n';
        std::exit(EXIT_FAILURE);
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

bool checkValues(const Tensor& tensor) {
    const auto* ptr =
        static_cast<const std::int32_t*>(tensor.data());

    for (std::size_t i = 0; i < tensor.numel(); ++i) {
        if (ptr[i] != static_cast<std::int32_t>(3 * i + 7)) {
            return false;
        }
    }

    return true;
}

int main() {
    try {
        constexpr std::int64_t N = 1025;

        // 创建 CPU 源数据
        Tensor host({N}, DType::INT32, Device::cpu());

        auto* ptr = static_cast<std::int32_t*>(host.data());

        for (std::int64_t i = 0; i < N; ++i) {
            ptr[i] = static_cast<std::int32_t>(3 * i + 7);
        }

        // CPU -> CPU
        Tensor hostCopy({N}, DType::INT32, Device::cpu());
        hostCopy.copyFrom(host);

        require(
            checkValues(hostCopy),
            "CPU to CPU copy"
        );

        // CPU -> GPU
        Tensor gpu = host.to(Device::cuda(0));

        require(
            gpu.device().isCUDA() &&
            gpu.shape() == host.shape() &&
            gpu.dtype() == host.dtype() &&
            gpu.nbytes() == host.nbytes(),
            "CPU to GPU metadata"
        );

        // GPU -> CPU
        Tensor back = gpu.to(Device::cpu());

        require(
            checkValues(back),
            "CPU-GPU-CPU roundtrip"
        );

        // GPU -> GPU
        Tensor gpuCopy = gpu.clone();

        require(
            gpuCopy.data() != gpu.data(),
            "GPU clone has independent storage"
        );

        Tensor gpuCopyBack = gpuCopy.to(Device::cpu());

        require(
            checkValues(gpuCopyBack),
            "GPU to GPU copy"
        );

        // CPU 深拷贝
        Tensor hostClone = host.clone();

        require(
            hostClone.data() != host.data(),
            "CPU clone has independent storage"
        );

        auto* clonePtr =
            static_cast<std::int32_t*>(hostClone.data());

        clonePtr[0] = -100;

        require(
            checkValues(host),
            "CPU clone modification does not affect source"
        );

        // 验证 GPU 深拷贝的独立性
        gpuCopy.copyFrom(hostClone);

        Tensor originalBack = gpu.to(Device::cpu());
        Tensor modifiedBack = gpuCopy.to(Device::cpu());

        require(
            checkValues(originalBack) &&
            static_cast<const std::int32_t*>(
                modifiedBack.data()
            )[0] == -100,
            "GPU clone modification does not affect source"
        );

        // 同设备 to 仍然创建独立副本
        Tensor sameDevice = host.to(Device::cpu());

        require(
            sameDevice.data() != host.data() &&
            checkValues(sameDevice),
            "Same-device to creates independent copy"
        );

        // 自身复制
        host.copyFrom(host);

        require(
            checkValues(host),
            "Self copy"
        );

        // 零元素 Tensor
        Tensor zero({2, 0, 4}, DType::FP16, Device::cpu());
        Tensor zeroGpu = zero.to(Device::cuda(0));

        require(
            zeroGpu.numel() == 0 &&
            zeroGpu.nbytes() == 0 &&
            zeroGpu.shape() == zero.shape() &&
            zeroGpu.device().isCUDA(),
            "Zero-element Tensor transfer"
        );

        // 非法形状
        Tensor wrongShape({N + 1}, DType::INT32);

        expectThrow([&] {
            wrongShape.copyFrom(host);
        }, "Reject mismatched shape");

        // 非法数据类型
        Tensor wrongDType({N}, DType::FP32);

        expectThrow([&] {
            wrongDType.copyFrom(host);
        }, "Reject mismatched dtype");

        // 未初始化 Tensor
        Tensor empty;

        expectThrow([&] {
            empty.clone();
        }, "Reject uninitialized Tensor clone");

        std::cout
            << "[PASS] All Tensor copy tests passed\n";

        return EXIT_SUCCESS;

    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
