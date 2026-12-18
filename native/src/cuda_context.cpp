#include "minillm/cuda_context.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <exception>
#include <stdexcept>

namespace minillm {

namespace {

// 析构期间只报告错误，不抛出异常
void reportCudaError(
    cudaError_t status,
    const char* operation
) noexcept {
    if (status != cudaSuccess) {
        std::fprintf(
            stderr,
            "%s failed: %s\n",
            operation,
            cudaGetErrorString(status)
        );
    }
}

}  // namespace

ScopedCudaDevice::ScopedCudaDevice(int index) {
    if (index < 0) {
        throw std::invalid_argument(
            "Invalid CUDA device index"
        );
    }

    // 保存原来的 GPU 设备
    CUDA_CHECK(cudaGetDevice(&previous_));

    // 仅在必要时进行设备切换
    if (previous_ != index) {
        CUDA_CHECK(cudaSetDevice(index));
        changed_ = true;
    }
}

ScopedCudaDevice::~ScopedCudaDevice() noexcept {
    if (changed_) {
        reportCudaError(
            cudaSetDevice(previous_),
            "Restore CUDA device"
        );
    }
}

CudaContext::CudaContext(Device device)
    : device_(device) {
    // Context 仅用于 CUDA 设备
    if (!device_.isCUDA()) {
        throw std::invalid_argument(
            "CudaContext requires a CUDA device"
        );
    }

    int count = 0;

    CUDA_CHECK(cudaGetDeviceCount(&count));

    if (device_.index() >= count) {
        throw std::invalid_argument(
            "CUDA device does not exist"
        );
    }

    ScopedCudaDevice guard(device_.index());

    // 创建独立的非阻塞 CUDA Stream
    CUDA_CHECK(cudaStreamCreateWithFlags(
        &stream_,
        cudaStreamNonBlocking
    ));
}

CudaContext::~CudaContext() noexcept {
    if (stream_ == nullptr) {
        return;
    }

    try {
        ScopedCudaDevice guard(device_.index());

        // 等待 Stream 中的工作完成
        reportCudaError(
            cudaStreamSynchronize(stream_),
            "Synchronize CUDA stream"
        );

        // 销毁 Stream
        reportCudaError(
            cudaStreamDestroy(stream_),
            "Destroy CUDA stream"
        );

    } catch (const std::exception& error) {
        std::fprintf(
            stderr,
            "CudaContext cleanup failed: %s\n",
            error.what()
        );
    }

    stream_ = nullptr;
}

Device CudaContext::device() const noexcept {
    return device_;
}

cudaStream_t CudaContext::stream() const noexcept {
    return stream_;
}

void CudaContext::synchronize() const {
    ScopedCudaDevice guard(device_.index());

    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

}  // namespace minillm
