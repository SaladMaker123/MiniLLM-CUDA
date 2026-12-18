#include "minillm/tensor.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace minillm
{

namespace
{

// Tensor 连续布局的计算结果
struct TensorLayout
{
    std::vector<std::int64_t> stride;
    std::size_t numel = 0;
};

// 根据 Shape 计算连续行优先布局
TensorLayout computeLayout(
    const std::vector<std::int64_t>& shape)
{
    // 当前版本暂不支持零维标量 Tensor
    if (shape.empty())
    {
        throw std::invalid_argument(
            "Tensor shape must have at least one dimension"
        );
    }

    // 检查所有维度
    for (std::int64_t dim : shape)
    {
        if (dim < 0)
        {
            throw std::invalid_argument(
                "Tensor dimension must be non-negative"
            );
        }
    }

    TensorLayout layout;
    layout.stride.resize(shape.size());

    std::int64_t running = 1;

    constexpr std::int64_t max_elements =
        std::numeric_limits<std::int64_t>::max();

    // 从最后一个维度向前计算步长
    for (std::size_t i = shape.size(); i > 0; --i)
    {
        const std::size_t idx = i - 1;

        const std::int64_t dim = shape[idx];

        layout.stride[idx] = running;

        // 计算乘积之前检查是否溢出
        if (dim != 0 &&
            running > max_elements / dim)
        {
            throw std::overflow_error(
                "Tensor shape or stride overflow"
            );
        }

        running *= dim;
    }

    // 检查元素数量能否由 size_t 表示
    if (static_cast<std::uintmax_t>(running) >
        std::numeric_limits<std::size_t>::max())
    {
        throw std::overflow_error(
            "Tensor numel exceeds size_t range"
        );
    }

    layout.numel = static_cast<std::size_t>(running);

    return layout;
}

// 计算内存字节数并检查溢出
std::size_t computeBytes(
    std::size_t numel,
    DType dtype)
{
    const std::size_t element_size = dtypeSize(dtype);

    if (numel >
        std::numeric_limits<std::size_t>::max() /
        element_size)
    {
        throw std::overflow_error(
            "Tensor byte size overflow"
        );
    }

    return numel * element_size;
}

} // namespace

// ============================================================
// 构造函数
// ============================================================

Tensor::Tensor(
    std::vector<std::int64_t> shape,
    DType dtype,
    Device device)
    : shape_(std::move(shape)),
      dtype_(dtype)
{
    // 计算连续布局
    TensorLayout layout = computeLayout(shape_);

    stride_ = std::move(layout.stride);
    numel_ = layout.numel;

    // 计算实际需要的内存大小
    const std::size_t bytes =
        computeBytes(numel_, dtype_);

    // 将内存申请交给 Buffer
    buffer_ = Buffer(bytes, device);
}

// ============================================================
// 移动构造函数
// ============================================================

Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)),
      stride_(std::move(other.stride_)),
      dtype_(other.dtype_),
      numel_(other.numel_),
      buffer_(std::move(other.buffer_))
{
    // 将源对象恢复为空 Tensor 状态
    other.shape_.clear();
    other.stride_.clear();
    other.dtype_ = DType::FP16;
    other.numel_ = 0;
}

// ============================================================
// 移动赋值函数
// ============================================================

Tensor& Tensor::operator=(Tensor&& other) noexcept
{
    if (this == &other)
    {
        return *this;
    }

    // Buffer 移动赋值自动释放旧资源
    buffer_ = std::move(other.buffer_);

    // 接管 Tensor 元数据
    shape_ = std::move(other.shape_);
    stride_ = std::move(other.stride_);
    dtype_ = other.dtype_;
    numel_ = other.numel_;

    // 恢复源对象的空状态
    other.shape_.clear();
    other.stride_.clear();
    other.dtype_ = DType::FP16;
    other.numel_ = 0;

    return *this;
}

// ============================================================
// 数据访问
// ============================================================

void* Tensor::data() noexcept
{
    return buffer_.data();
}

const void* Tensor::data() const noexcept
{
    return buffer_.data();
}

// ============================================================
// Shape 与 Stride
// ============================================================

const std::vector<std::int64_t>&
Tensor::shape() const noexcept
{
    return shape_;
}

const std::vector<std::int64_t>&
Tensor::stride() const noexcept
{
    return stride_;
}

std::size_t Tensor::ndim() const noexcept
{
    return shape_.size();
}

// ============================================================
// 元素数量及内存大小
// ============================================================

std::size_t Tensor::numel() const noexcept
{
    return numel_;
}

std::size_t Tensor::nbytes() const noexcept
{
    return buffer_.bytes();
}

// ============================================================
// 数据类型与设备
// ============================================================

DType Tensor::dtype() const noexcept
{
    return dtype_;
}

Device Tensor::device() const noexcept
{
    return buffer_.device();
}

// ============================================================
// 状态检查
// ============================================================

bool Tensor::empty() const noexcept
{
    return numel_ == 0;
}

bool Tensor::isContiguous() const noexcept
{
    // 当前版本只支持连续布局
    return true;
}

} // namespace minillm


namespace minillm {

void Tensor::reshape(
    std::vector<std::int64_t> newShape
) {
    // 未初始化的 Tensor 不允许 Reshape
    if (shape_.empty()) {
        throw std::invalid_argument(
            "Uninitialized Tensor"
        );
    }

    // 复用已有函数计算新布局
    auto layout = computeLayout(newShape);

    // Reshape 前后元素数量必须相同
    if (layout.numel != numel_) {
        throw std::invalid_argument(
            "Reshape changes element count"
        );
    }

    // 仅更新元数据，不修改 Buffer
    shape_.swap(newShape);
    stride_.swap(layout.stride);
}

}  // namespace minillm
