#pragma once

#include "minillm/buffer.h"
#include "minillm/dtype.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace minillm
{

class Tensor
{
private:
    // Tensor 逻辑形状
    std::vector<std::int64_t> shape_;

    // 连续行优先布局的元素步长
    std::vector<std::int64_t> stride_;

    // 元素数据类型
    DType dtype_ = DType::FP16;

    // 元素总数量
    std::size_t numel_ = 0;

    // 底层内存资源
    Buffer buffer_;

public:

    // 将源 Tensor 的数据复制到当前 Tensor
    void copyFrom(const Tensor& source);

    // 在相同设备上创建独立副本
    Tensor clone() const;

    // 在指定设备上创建独立副本
    Tensor to(Device target) const;

    // 修改 Tensor 形状，不改变实际存储空间
    void reshape(std::vector<std::int64_t> newShape);


    // 创建空 Tensor
    Tensor() noexcept = default;

    // 创建指定形状、类型和设备的 Tensor
    explicit Tensor(
        std::vector<std::int64_t> shape,
        DType dtype,
        Device device = Device::cpu()
    );

    // Buffer 自动负责释放资源
    ~Tensor() = default;

    // 禁止隐式拷贝
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    // 支持移动语义
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    // 获取数据指针
    void* data() noexcept;
    const void* data() const noexcept;

    // 获取 Tensor 形状及步长
    const std::vector<std::int64_t>& shape() const noexcept;
    const std::vector<std::int64_t>& stride() const noexcept;

    // 获取维度数量
    std::size_t ndim() const noexcept;

    // 获取元素数量与内存大小
    std::size_t numel() const noexcept;
    std::size_t nbytes() const noexcept;

    // 获取数据类型和设备
    DType dtype() const noexcept;
    Device device() const noexcept;

    // 判断 Tensor 状态
    bool empty() const noexcept;
    bool isContiguous() const noexcept;
};

} // namespace minillm
