#include "minillm/buffer.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <new>
#include <stdexcept>

namespace minillm
{

namespace
{

// 检查 GPU 设备编号是否合法
void validateCudaDevice(int index)
{
    int count = 0;

    CUDA_CHECK(cudaGetDeviceCount(&count));

    if (index < 0 || index >= count)
    {
        throw std::invalid_argument(
            "CUDA device index out of range"
        );
    }
}

// 临时切换 CUDA 设备，并在离开作用域时恢复原设备
class CudaDeviceGuard
{
private:
    int previous_device_ = 0;
    bool switched_ = false;

public:
    explicit CudaDeviceGuard(int index)
    {
        CUDA_CHECK(cudaGetDevice(&previous_device_));

        if (previous_device_ != index)
        {
            CUDA_CHECK(cudaSetDevice(index));
            switched_ = true;
        }
    }

    ~CudaDeviceGuard() noexcept
    {
        if (switched_)
        {
            cudaError_t status =
                cudaSetDevice(previous_device_);

            if (status != cudaSuccess)
            {
                std::fprintf(
                    stderr,
                    "Failed to restore CUDA device: %s\n",
                    cudaGetErrorString(status)
                );
            }
        }
    }

    CudaDeviceGuard(const CudaDeviceGuard&) = delete;
    CudaDeviceGuard& operator=(
        const CudaDeviceGuard&) = delete;
};

} // namespace

// ============================================================
// 构造函数
// ============================================================

Buffer::Buffer(std::size_t bytes, Device device)
    : bytes_(bytes), device_(device)
{
    // CUDA 设备必须真实存在
    if (device_.isCUDA())
    {
        validateCudaDevice(device_.index());
    }

    // 零字节 Buffer 不申请内存
    if (bytes_ == 0)
    {
        return;
    }

    // CPU 内存申请
    if (device_.isCPU())
    {
        data_ = std::malloc(bytes_);

        if (data_ == nullptr)
        {
            throw std::bad_alloc();
        }
    }
    // GPU 显存申请
    else if (device_.isCUDA())
    {
        CudaDeviceGuard guard(device_.index());

        CUDA_CHECK(cudaMalloc(
            &data_,
            bytes_
        ));
    }
}

// ============================================================
// 析构函数
// ============================================================

Buffer::~Buffer() noexcept
{
    reset();
}

// ============================================================
// 移动构造函数
// ============================================================

Buffer::Buffer(Buffer&& other) noexcept
    : data_(other.data_),
      bytes_(other.bytes_),
      device_(other.device_)
{
    // 清空源对象，转移资源所有权
    other.data_ = nullptr;
    other.bytes_ = 0;
    other.device_ = Device::cpu();
}

// ============================================================
// 移动赋值运算符
// ============================================================

Buffer& Buffer::operator=(Buffer&& other) noexcept
{
    // 防止自移动赋值
    if (this == &other)
    {
        return *this;
    }

    // 释放当前对象原有资源
    reset();

    // 接管源对象资源
    data_ = other.data_;
    bytes_ = other.bytes_;
    device_ = other.device_;

    // 清空源对象
    other.data_ = nullptr;
    other.bytes_ = 0;
    other.device_ = Device::cpu();

    return *this;
}

// ============================================================
// 数据及属性访问接口
// ============================================================

void* Buffer::data() noexcept
{
    return data_;
}

const void* Buffer::data() const noexcept
{
    return data_;
}

std::size_t Buffer::bytes() const noexcept
{
    return bytes_;
}

Device Buffer::device() const noexcept
{
    return device_;
}

bool Buffer::empty() const noexcept
{
    return data_ == nullptr;
}

// ============================================================
// 资源释放
// ============================================================

void Buffer::reset() noexcept
{
    if (data_ != nullptr)
    {
        if (device_.isCPU())
        {
            std::free(data_);
        }
        else if (device_.isCUDA())
        {
            // 释放函数不能向外抛出异常
            try
            {
                CudaDeviceGuard guard(device_.index());

                cudaError_t status = cudaFree(data_);

                if (status != cudaSuccess)
                {
                    std::fprintf(
                        stderr,
                        "cudaFree failed: %s\n",
                        cudaGetErrorString(status)
                    );
                }
            }
            catch (const std::exception& e)
            {
                std::fprintf(
                    stderr,
                    "CUDA Buffer reset failed: %s\n",
                    e.what()
                );
            }
        }
    }

    // 恢复为空 Buffer 状态
    data_ = nullptr;
    bytes_ = 0;
    device_ = Device::cpu();
}

} // namespace minillm
