#pragma once

#include <cstddef>
#include <stdexcept>

namespace minillm
{

// Tensor 数据类型
enum class DType
{
    FP16,
    FP32,
    BF16,
    INT32,
    INT64
};

// 返回单个元素所占用的字节数
inline std::size_t dtypeSize(DType dtype)
{
    switch (dtype)
    {
        case DType::FP16:
            return 2;

        case DType::FP32:
            return 4;

        case DType::BF16:
            return 2;

        case DType::INT32:
            return 4;

        case DType::INT64:
            return 8;
    }

    throw std::invalid_argument(
        "Unsupported dtype"
    );
}

// 返回数据类型名称
inline const char* dtypeName(DType dtype)
{
    switch (dtype)
    {
        case DType::FP16:
            return "FP16";

        case DType::FP32:
            return "FP32";

        case DType::BF16:
            return "BF16";

        case DType::INT32:
            return "INT32";

        case DType::INT64:
            return "INT64";
    }

    throw std::invalid_argument(
        "Unsupported dtype"
    );
}

} // namespace minillm
