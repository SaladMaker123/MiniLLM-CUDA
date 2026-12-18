#include "minillm/tensor.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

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

int main() {
    try {
        // CPU Tensor
        Tensor cpu({2, 6}, DType::INT32, Device::cpu());

        auto* data =
            static_cast<std::int32_t*>(cpu.data());

        for (int i = 0; i < 12; ++i) {
            data[i] = i;
        }

        void* cpuAddress = cpu.data();

        cpu.reshape({3, 4});

        require(
            cpu.shape() ==
                std::vector<std::int64_t>{3, 4},
            "CPU reshape shape"
        );

        require(
            cpu.stride() ==
                std::vector<std::int64_t>{4, 1},
            "CPU reshape stride"
        );

        require(
            cpu.numel() == 12 &&
            cpu.nbytes() == 48,
            "CPU reshape size unchanged"
        );

        require(
            cpu.data() == cpuAddress,
            "CPU reshape address unchanged"
        );

        bool cpuValuesCorrect = true;

        for (int i = 0; i < 12; ++i) {
            if (data[i] != i) {
                cpuValuesCorrect = false;
            }
        }

        require(
            cpuValuesCorrect,
            "CPU reshape values unchanged"
        );

        // GPU Tensor
        Tensor gpu = cpu.to(Device::cuda(0));

        void* gpuAddress = gpu.data();

        gpu.reshape({2, 2, 3});

        require(
            gpu.shape() ==
                std::vector<std::int64_t>{2, 2, 3},
            "GPU reshape shape"
        );

        require(
            gpu.stride() ==
                std::vector<std::int64_t>{6, 3, 1},
            "GPU reshape stride"
        );

        require(
            gpu.data() == gpuAddress &&
            gpu.numel() == 12 &&
            gpu.nbytes() == 48 &&
            gpu.device().isCUDA() &&
            gpu.dtype() == DType::INT32,
            "GPU reshape storage unchanged"
        );

        Tensor back = gpu.to(Device::cpu());

        const auto* backData =
            static_cast<const std::int32_t*>(back.data());

        bool gpuValuesCorrect = true;

        for (int i = 0; i < 12; ++i) {
            if (backData[i] != i) {
                gpuValuesCorrect = false;
            }
        }

        require(
            gpuValuesCorrect,
            "GPU reshape values unchanged"
        );

        // Qwen2.5 Query Head 拆分
        Tensor Q(
            {1, 256, 896},
            DType::FP16,
            Device::cuda(0)
        );

        void* qAddress = Q.data();

        Q.reshape({1, 256, 14, 64});

        require(
            Q.shape() ==
                std::vector<std::int64_t>{1, 256, 14, 64},
            "Qwen Query head split shape"
        );

        require(
            Q.stride() ==
                std::vector<std::int64_t>{
                    229376, 896, 64, 1
                },
            "Qwen Query head split stride"
        );

        require(
            Q.data() == qAddress &&
            Q.numel() == 229376 &&
            Q.nbytes() == 458752,
            "Qwen Query storage unchanged"
        );

        // Head 合并
        Q.reshape({1, 256, 896});

        require(
            Q.shape() ==
                std::vector<std::int64_t>{1, 256, 896} &&
            Q.data() == qAddress,
            "Qwen head merge"
        );

        // 零元素 Tensor
        Tensor zero({2, 0, 4}, DType::FP16);

        zero.reshape({0, 8});

        require(
            zero.numel() == 0 &&
            zero.shape() ==
                std::vector<std::int64_t>{0, 8} &&
            zero.stride() ==
                std::vector<std::int64_t>{8, 1},
            "Zero-element Tensor reshape"
        );

        // 非法元素数量
        expectThrow([&] {
            cpu.reshape({5, 5});
        }, "Reject mismatched element count");

        // 非法维度
        expectThrow([&] {
            cpu.reshape({-1, 4});
        }, "Reject negative dimension");

        // 不支持零维标量
        expectThrow([&] {
            cpu.reshape({});
        }, "Reject empty shape");

        // 整数溢出
        expectThrow([&] {
            cpu.reshape({
                std::numeric_limits<std::int64_t>::max(),
                2
            });
        }, "Reject element count overflow");

        // 异常不应破坏原来的 Tensor
        require(
            cpu.shape() ==
                std::vector<std::int64_t>{3, 4} &&
            cpu.stride() ==
                std::vector<std::int64_t>{4, 1} &&
            cpu.data() == cpuAddress &&
            cpu.numel() == 12,
            "Tensor unchanged after invalid reshape"
        );

        // 默认构造 Tensor
        Tensor empty;

        expectThrow([&] {
            empty.reshape({0});
        }, "Reject uninitialized Tensor reshape");

        std::cout
            << "[PASS] All Tensor reshape tests passed\n";

        return EXIT_SUCCESS;

    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
