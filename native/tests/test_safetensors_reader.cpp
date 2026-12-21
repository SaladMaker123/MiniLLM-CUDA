#include "minillm/safetensors_reader.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace minillm;
using Json = nlohmann::json;

template <typename Func>
void expectFailure(Func func, const char* name)
{
    try {
        func();
    }
    catch (const std::exception&) {
        std::cout << "[PASS] " << name << '\n';
        return;
    }

    throw std::runtime_error(
        std::string("Expected failure: ") + name);
}

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "Usage: test_safetensors_reader "
                     "<file> <mode>\n";
        return 1;
    }

    const std::string mode = argv[2];

    // 检查非法文件是否被拒绝
    if (mode == "--expect-invalid") {
        try {
            SafetensorsReader reader(argv[1]);
        }
        catch (const std::exception& e) {
            std::cout << "[PASS] Invalid file rejected: "
                      << e.what() << '\n';

            return 0;
        }

        std::cerr << "[FAIL] Invalid file accepted\n";
        return 1;
    }

    try {
        SafetensorsReader reader(argv[1]);

        // 输出所有权重的元数据
        if (mode == "--manifest") {
            Json manifest = Json::object();

            for (const auto& name : reader.tensorNames()) {
                const auto& info = reader.info(name);

                manifest[name] = {
                    {"dtype", dtypeName(info.dtype)},
                    {"shape", info.shape},
                    {"bytes", info.byteSize}
                };
            }

            std::cout << manifest.dump() << '\n';

            return 0;
        }

        // 依次输出全部原始权重数据
        if (mode == "--raw") {
            for (const auto& name : reader.tensorNames()) {
                const auto& info = reader.info(name);

                std::vector<char> data(info.byteSize);

                reader.readTensor(
                    name, data.data(), data.size());

                if (!data.empty()) {
                    std::cout.write(
                        data.data(),
                        static_cast<std::streamsize>(data.size()));
                }
            }

            return std::cout ? 0 : 1;
        }

        // 检查非法读取和空 Tensor 的读取
        if (mode == "--read-errors") {
            const auto& info = reader.info("fp16");

            expectFailure([&]() {
                reader.info("missing");
            }, "Unknown tensor name");

            expectFailure([&]() {
                reader.readTensor("fp16", nullptr, info.byteSize);
            }, "Null destination");

            expectFailure([&]() {
                reader.readTensor("fp16", nullptr, info.byteSize + 1);
            }, "Incorrect destination size");

            reader.readTensor("empty", nullptr, 0);

            std::cout << "[PASS] Empty tensor read\n";

            return 0;
        }

        throw std::runtime_error("Unknown test mode");
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
