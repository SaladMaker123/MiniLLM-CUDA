#pragma once

#include "minillm/device.h"

#include <cuda_runtime_api.h>

namespace minillm {

// 临时切换 CUDA 设备，并在析构时恢复
class ScopedCudaDevice {
public:
    explicit ScopedCudaDevice(int index);

    ~ScopedCudaDevice() noexcept;

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;

    ScopedCudaDevice& operator=(
        const ScopedCudaDevice&
    ) = delete;

private:
    int previous_ = 0;
    bool changed_ = false;
};

// CUDA 执行环境
class CudaContext {
public:
    explicit CudaContext(
        Device device = Device::cuda(0)
    );

    ~CudaContext() noexcept;

    // 禁止复制和移动
    CudaContext(const CudaContext&) = delete;

    CudaContext& operator=(
        const CudaContext&
    ) = delete;

    CudaContext(CudaContext&&) = delete;

    CudaContext& operator=(
        CudaContext&&
    ) = delete;

    // 获取当前设备
    Device device() const noexcept;

    // 获取 CUDA Stream
    cudaStream_t stream() const noexcept;

    // 等待当前 Stream 完成
    void synchronize() const;

private:
    Device device_;
    cudaStream_t stream_ = nullptr;
};

}  // namespace minillm
