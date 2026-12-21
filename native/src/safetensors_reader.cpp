#include "minillm/safetensors_reader.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace minillm {
namespace {

using Json = nlohmann::json;

constexpr uint64_t MAX_HEADER_BYTES = 100000000;

// 读取指定数量的字节
void readExact(
    std::ifstream& file,
    void* destination,
    std::size_t bytes)
{
    if (bytes == 0) {
        return;
    }

    if (bytes > static_cast<uint64_t>(
            std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("Read size overflow");
    }

    file.read(
        static_cast<char*>(destination),
        static_cast<std::streamsize>(bytes));

    if (!file) {
        throw std::runtime_error(
            "Unexpected end of safetensors file");
    }
}

// 解析小端序的 64 位整数
uint64_t readHeaderLength(std::ifstream& file)
{
    unsigned char data[8];

    readExact(file, data, sizeof(data));

    uint64_t length = 0;

    for (int i = 0; i < 8; ++i) {
        length |= static_cast<uint64_t>(data[i]) << (8 * i);
    }

    return length;
}

// 将 Safetensors 数据类型映射到自研 DType
DType parseDType(const std::string& name)
{
    if (name == "F16")  return DType::FP16;
    if (name == "BF16") return DType::BF16;
    if (name == "F32")  return DType::FP32;
    if (name == "I32")  return DType::INT32;
    if (name == "I64")  return DType::INT64;

    throw std::runtime_error(
        "Unsupported safetensors dtype: " + name);
}

// 读取非负整数
uint64_t readUnsigned(const Json& value)
{
    if (value.is_number_unsigned()) {
        return value.get<uint64_t>();
    }

    if (value.is_number_integer()) {
        const int64_t number = value.get<int64_t>();

        if (number >= 0) {
            return static_cast<uint64_t>(number);
        }
    }

    throw std::runtime_error("Expected nonnegative integer");
}

// 带溢出检查的乘法
uint64_t checkedMultiply(uint64_t a, uint64_t b)
{
    if (b != 0 &&
        a > std::numeric_limits<uint64_t>::max() / b) {
        throw std::runtime_error("Tensor size overflow");
    }

    return a * b;
}

// 计算 Tensor 所占用的字节数
uint64_t calculateBytes(
    const std::vector<int64_t>& shape,
    DType dtype)
{
    // 任意一个维度为 0，元素数量即为 0
    for (const int64_t dim : shape) {
        if (dim == 0) {
            return 0;
        }
    }

    uint64_t numel = 1;

    for (const int64_t dim : shape) {
        numel = checkedMultiply(
            numel, static_cast<uint64_t>(dim));
    }

    return checkedMultiply(numel, dtypeSize(dtype));
}

}  // namespace

SafetensorsReader::SafetensorsReader(
    const std::string& path)
    : file_(path, std::ios::binary)
{
    // 1. 打开文件并获取文件大小
    if (!file_.is_open()) {
        throw std::runtime_error(
            "Cannot open safetensors file: " + path);
    }

    file_.seekg(0, std::ios::end);

    const std::streamoff fileEnd = file_.tellg();

    if (fileEnd < 8) {
        throw std::runtime_error("Invalid file size");
    }

    const uint64_t fileSize =
        static_cast<uint64_t>(fileEnd);

    file_.seekg(0, std::ios::beg);

    // 2. 读取前 8 字节的 Header Length
    const uint64_t headerLength = readHeaderLength(file_);

    if (headerLength == 0 ||
        headerLength > MAX_HEADER_BYTES ||
        headerLength > fileSize - 8) {
        throw std::runtime_error("Invalid header length");
    }

    // 3. 读取 JSON Header
    std::string header(
        static_cast<std::size_t>(headerLength), '\0');

    readExact(file_, header.data(), header.size());

    if (header.front() != '{') {
        throw std::runtime_error("Invalid JSON header");
    }

    // 检查 JSON 中是否存在重复的键
    std::vector<std::unordered_set<std::string>> keys;

    auto callback = [&keys](
        int,
        Json::parse_event_t event,
        Json& parsed)
    {
        if (event == Json::parse_event_t::object_start) {
            keys.emplace_back();
        }
        else if (event == Json::parse_event_t::key) {
            const auto key = parsed.get<std::string>();

            if (!keys.back().insert(key).second) {
                throw std::runtime_error(
                    "Duplicate JSON key: " + key);
            }
        }
        else if (event == Json::parse_event_t::object_end) {
            keys.pop_back();
        }

        return true;
    };

    const Json j = Json::parse(header, callback);

    if (!j.is_object()) {
        throw std::runtime_error("Header must be an object");
    }

    // 4. 确定实际数据区域
    dataStart_ = 8 + headerLength;

    const uint64_t dataBytes = fileSize - dataStart_;

    std::vector<std::pair<uint64_t, uint64_t>> ranges;

    // 5. 解析每个权重的元数据
    for (auto it = j.begin(); it != j.end(); ++it) {
        const std::string name = it.key();
        const Json& value = it.value();

        // 特殊元数据不属于 Tensor
        if (name == "__metadata__") {
            if (!value.is_object()) {
                throw std::runtime_error("Invalid metadata");
            }

            for (const auto& item : value) {
                if (!item.is_string()) {
                    throw std::runtime_error(
                        "Invalid metadata value");
                }
            }

            continue;
        }

        SafeTensorInfo info{};

        info.dtype = parseDType(
            value.at("dtype").get<std::string>());

        // 读取 Shape
        const auto& shape = value.at("shape");

        if (!shape.is_array()) {
            throw std::runtime_error("Invalid tensor shape");
        }

        for (const auto& dim : shape) {
            const uint64_t d = readUnsigned(dim);

            if (d > static_cast<uint64_t>(
                    std::numeric_limits<int64_t>::max())) {
                throw std::runtime_error(
                    "Tensor dimension overflow");
            }

            info.shape.push_back(
                static_cast<int64_t>(d));
        }

        // 读取数据起始及结束偏移
        const auto& offsets = value.at("data_offsets");

        if (!offsets.is_array() || offsets.size() != 2) {
            throw std::runtime_error("Invalid data offsets");
        }

        const uint64_t begin = readUnsigned(offsets[0]);
        const uint64_t end   = readUnsigned(offsets[1]);

        if (begin > end || end > dataBytes) {
            throw std::runtime_error("Tensor offset out of range");
        }

        const uint64_t expectedBytes =
            calculateBytes(info.shape, info.dtype);

        if (end - begin != expectedBytes) {
            throw std::runtime_error(
                "Tensor byte size mismatch: " + name);
        }

        if (expectedBytes >
            std::numeric_limits<std::size_t>::max()) {
            throw std::runtime_error("Tensor size overflow");
        }

        info.dataOffset = begin;

        info.byteSize =
            static_cast<std::size_t>(expectedBytes);

        tensors_.emplace(name, std::move(info));

        ranges.emplace_back(begin, end);
    }

    // 6. 检查数据区域是否存在重叠或空洞
    std::sort(ranges.begin(), ranges.end());

    uint64_t cursor = 0;

    for (const auto& range : ranges) {
        if (range.first != cursor) {
            throw std::runtime_error(
                "Overlapping tensor data or data gap");
        }

        cursor = range.second;
    }

    if (cursor != dataBytes) {
        throw std::runtime_error(
            "Unindexed bytes in tensor data region");
    }
}

bool SafetensorsReader::contains(
    const std::string& name) const
{
    return tensors_.find(name) != tensors_.end();
}

const SafeTensorInfo& SafetensorsReader::info(
    const std::string& name) const
{
    const auto it = tensors_.find(name);

    if (it == tensors_.end()) {
        throw std::runtime_error(
            "Tensor not found: " + name);
    }

    return it->second;
}

std::vector<std::string>
SafetensorsReader::tensorNames() const
{
    std::vector<std::string> names;

    names.reserve(tensors_.size());

    for (const auto& entry : tensors_) {
        names.push_back(entry.first);
    }

    std::sort(names.begin(), names.end());

    return names;
}

std::size_t SafetensorsReader::numTensors() const noexcept
{
    return tensors_.size();
}

void SafetensorsReader::readTensor(
    const std::string& name,
    void* destination,
    std::size_t bytes)
{
    const SafeTensorInfo& metadata = info(name);

    // 调用者必须提供正确大小的内存
    if (bytes != metadata.byteSize) {
        throw std::runtime_error(
            "Incorrect destination byte size");
    }

    if (bytes == 0) {
        return;
    }

    if (destination == nullptr) {
        throw std::runtime_error(
            "Null destination pointer");
    }

    // 计算权重在整个文件中的绝对偏移
    const uint64_t absoluteOffset =
        dataStart_ + metadata.dataOffset;

    // 定位并读取实际权重数据
    file_.clear();

    file_.seekg(
        static_cast<std::streamoff>(absoluteOffset),
        std::ios::beg);

    if (!file_) {
        throw std::runtime_error("Tensor seek failed");
    }

    readExact(file_, destination, bytes);
}

}  // namespace minillm
