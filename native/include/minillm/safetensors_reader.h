#pragma once

#include "minillm/dtype.h"

#include <cstdint>
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map>

namespace minillm {

// 单个权重的元数据
struct SafeTensorInfo {
    DType dtype;
    std::vector<int64_t> shape;

    uint64_t dataOffset;
    std::size_t byteSize;
};

class SafetensorsReader {
public:
    explicit SafetensorsReader(const std::string& path);

    SafetensorsReader(const SafetensorsReader&) = delete;

    SafetensorsReader& operator=(
        const SafetensorsReader&) = delete;

    // 检查权重是否存在
    bool contains(const std::string& name) const;

    // 获取权重元数据
    const SafeTensorInfo& info(
        const std::string& name) const;

    // 获取所有权重名称
    std::vector<std::string> tensorNames() const;

    // 获取权重 Tensor 数量
    std::size_t numTensors() const noexcept;

    // 将原始权重读取到调用者提供的 CPU 内存
    void readTensor(
        const std::string& name,
        void* destination,
        std::size_t bytes);

private:
    // 持有权重文件
    std::ifstream file_;

    // Data Buffer 在文件中的起始位置
    uint64_t dataStart_ = 0;

    // 权重名称与元数据的映射
    std::unordered_map<std::string, SafeTensorInfo> tensors_;
};

}  // namespace minillm
