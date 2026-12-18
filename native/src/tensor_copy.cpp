#include "minillm/tensor.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace minillm {

namespace {

// 临时切换 CUDA 设备，并在离开作用域时恢复
class CopyDeviceGuard {
public:
    explicit CopyDeviceGuard(int target) {
        CUDA_CHECK(cudaGetDevice(&previous_));

        if (previous_ != target) {
            CUDA_CHECK(cudaSetDevice(target));
            changed_ = true;
        }
    }

    ~CopyDeviceGuard() noexcept {
        if (changed_) {
            cudaError_t status = cudaSetDevice(previous_);

            if (status != cudaSuccess) {
                std::fprintf(
                    stderr,
                    "Failed to restore CUDA device: %s\n",
                    cudaGetErrorString(status)
                );
            }
        }
    }

    CopyDeviceGuard(const CopyDeviceGuard&) = delete;
    CopyDeviceGuard& operator=(const CopyDeviceGuard&) = delete;

private:
    int previous_ = 0;
    bool changed_ = false;
};

}  // namespace

void Tensor::copyFrom(const Tensor& source) {
    // 不允许使用默认构造或移动后的空 Tensor
    if (shape().empty() || source.shape().empty()) {
        throw std::invalid_argument("Uninitialized Tensor");
    }

    // 检查形状
    if (shape() != source.shape()) {
        throw std::invalid_argument("Tensor shape mismatch");
    }

    // 检查数据类型
    if (dtype() != source.dtype()) {
        throw std::invalid_argument("Tensor dtype mismatch");
    }

    // 自身复制不需要任何操作
    if (this == &source) {
        return;
    }

    const Device src = source.device();
    const Device dst = device();

    // 当前阶段不支持跨 GPU 复制
    if (src.isCUDA() && dst.isCUDA() &&
        src.index() != dst.index()) {
        throw std::runtime_error(
            "Cross-GPU Tensor copy is not supported"
        );
    }

    // 零元素 Tensor 无需复制
    if (nbytes() == 0) {
        return;
    }

    // CPU -> CPU
    if (src.isCPU() && dst.isCPU()) {
        std::memcpy(
            data(),
            source.data(),
            nbytes()
        );
        return;
    }

    // 选择执行复制操作的 CUDA 设备
    const int cudaDevice =
        dst.isCUDA() ? dst.index() : src.index();

    CopyDeviceGuard guard(cudaDevice);

    cudaMemcpyKind kind;

    if (src.isCPU() && dst.isCUDA()) {
        // CPU -> GPU
        kind = cudaMemcpyHostToDevice;

    } else if (src.isCUDA() && dst.isCPU()) {
        // GPU -> CPU
        kind = cudaMemcpyDeviceToHost;

    } else {
        // 同一 GPU 内部复制
        kind = cudaMemcpyDeviceToDevice;
    }

    CUDA_CHECK(cudaMemcpy(
        data(),
        source.data(),
        nbytes(),
        kind
    ));

    // 保证默认流上的复制工作已经完成
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

Tensor Tensor::clone() const {
    return to(device());
}

Tensor Tensor::to(Device target) const {
    if (shape().empty()) {
        throw std::invalid_argument("Uninitialized Tensor");
    }

    if (device().isCUDA() && target.isCUDA() &&
        device().index() != target.index()) {
        throw std::runtime_error(
            "Cross-GPU Tensor copy is not supported"
        );
    }

    // 在目标设备上创建独立 Tensor
    Tensor result(shape(), dtype(), target);

    // 复制实际数据
    result.copyFrom(*this);

    return result;
}

}  // namespace minillm
