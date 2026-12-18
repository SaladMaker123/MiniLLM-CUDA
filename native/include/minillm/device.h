#pragma once

#include <stdexcept>
#include <string>

namespace minillm
{

// 设备类型
enum class DeviceType
{
    CPU,
    CUDA
};

class Device
{
private:
    DeviceType type_ = DeviceType::CPU;
    int index_ = -1;

    // 内部构造函数
    Device(DeviceType type, int index) noexcept
        : type_(type), index_(index)
    {
    }

public:
    // 默认设备为 CPU
    Device() noexcept = default;

    // 创建 CPU 设备描述
    static Device cpu() noexcept
    {
        return Device(DeviceType::CPU, -1);
    }

    // 创建 CUDA 设备描述
    static Device cuda(int index = 0)
    {
        if (index < 0)
        {
            throw std::invalid_argument(
                "CUDA device index must be non-negative"
            );
        }

        return Device(DeviceType::CUDA, index);
    }

    // 获取设备类型
    DeviceType type() const noexcept
    {
        return type_;
    }

    // 获取设备编号
    int index() const noexcept
    {
        return index_;
    }

    // 判断是否为 CPU 设备
    bool isCPU() const noexcept
    {
        return type_ == DeviceType::CPU;
    }

    // 判断是否为 CUDA 设备
    bool isCUDA() const noexcept
    {
        return type_ == DeviceType::CUDA;
    }

    // 将设备信息转换成字符串
    std::string toString() const
    {
        if (isCPU())
        {
            return "cpu";
        }

        return "cuda:" + std::to_string(index_);
    }

    // 比较两个设备是否相同
    bool operator==(const Device& other) const noexcept
    {
        return type_ == other.type_
            && index_ == other.index_;
    }

    bool operator!=(const Device& other) const noexcept
    {
        return !(*this == other);
    }
};

} // namespace minillm
