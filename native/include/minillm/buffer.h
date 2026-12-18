#pragma once

#include "minillm/device.h"

#include <cstddef>

namespace minillm
{

class Buffer
{
private:
    // 数据存储空间的起始地址
    void* data_ = nullptr;

    // 内存大小，单位为字节
    std::size_t bytes_ = 0;

    // 内存所在设备
    Device device_ = Device::cpu();

public:
    // 创建空 Buffer
    Buffer() noexcept = default;

    // 申请指定大小的内存
    explicit Buffer(
        std::size_t bytes,
        Device device = Device::cpu()
    );

    // 释放资源
    ~Buffer() noexcept;

    // 禁止拷贝
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    // 支持移动构造与移动赋值
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    // 获取可写数据指针
    void* data() noexcept;

    // 获取只读数据指针
    const void* data() const noexcept;

    // 获取内存字节数
    std::size_t bytes() const noexcept;

    // 获取设备信息
    Device device() const noexcept;

    // 判断是否为空
    bool empty() const noexcept;

    // 释放当前资源并恢复空状态
    void reset() noexcept;
};

} // namespace minillm
