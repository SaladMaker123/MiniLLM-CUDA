#include "minillm/model.h"
#include "minillm/generation.h"
#include "minillm/tokenizer.h"
#include "minillm/model_config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using namespace minillm;

namespace {

// 命令行推理参数
struct Options {
    std::string modelDir;
    std::string prompt;

    std::string systemPrompt =
        "You are Qwen, created by Alibaba Cloud. "
        "You are a helpful assistant.";

    int64_t maxNewTokens = 128;
    int64_t maxSeqLen = 0;

    int device = 0;

    bool raw = false;
    bool ignoreEos = false;
    bool json = false;
    bool hasPrompt = false;
    bool customSystem = false;
    bool help = false;
};

void printUsage() {
    std::cout
        << "MiniLLM-CUDA Native Inference\n\n"
        << "Usage:\n"
        << "  minillm_infer --model-dir PATH "
        << "--prompt TEXT [options]\n\n"
        << "Options:\n"
        << "  --max-new-tokens N    Default: 128\n"
        << "  --max-seq-len N       Default: automatic\n"
        << "  --device N            Default: 0\n"
        << "  --system TEXT         Custom system prompt\n"
        << "  --raw                 Raw text completion\n"
        << "  --ignore-eos          Disable early stopping\n"
        << "  --json                JSON output\n"
        << "  --help                Show usage\n";
}

int64_t parseNumber(
    const std::string& value,
    const std::string& option
) {
    int64_t result = 0;

    const auto parsed = std::from_chars(
        value.data(),
        value.data() + value.size(),
        result
    );

    if (parsed.ec != std::errc() ||
        parsed.ptr != value.data() + value.size() ||
        result < 0) {
        throw std::invalid_argument(
            "Invalid value for " + option
        );
    }

    return result;
}

Options parseOptions(int argc, char** argv) {
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        auto nextValue = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(
                    "Missing value for " + arg
                );
            }

            return argv[++i];
        };

        if (arg == "--help") {
            options.help = true;
            return options;
        }

        if (arg == "--model-dir") {
            options.modelDir = nextValue();

        } else if (arg == "--prompt") {
            options.prompt = nextValue();
            options.hasPrompt = true;

        } else if (arg == "--system") {
            options.systemPrompt = nextValue();
            options.customSystem = true;

        } else if (arg == "--max-new-tokens") {
            options.maxNewTokens =
                parseNumber(nextValue(), arg);

        } else if (arg == "--max-seq-len") {
            options.maxSeqLen =
                parseNumber(nextValue(), arg);

        } else if (arg == "--device") {
            const int64_t device =
                parseNumber(nextValue(), arg);

            if (device > std::numeric_limits<int>::max()) {
                throw std::invalid_argument(
                    "Invalid CUDA device index"
                );
            }

            options.device = static_cast<int>(device);

        } else if (arg == "--raw") {
            options.raw = true;

        } else if (arg == "--ignore-eos") {
            options.ignoreEos = true;

        } else if (arg == "--json") {
            options.json = true;

        } else {
            throw std::invalid_argument(
                "Unknown option: " + arg
            );
        }
    }

    if (options.modelDir.empty()) {
        throw std::invalid_argument(
            "--model-dir is required"
        );
    }

    if (!options.hasPrompt || options.prompt.empty()) {
        throw std::invalid_argument(
            "A non-empty --prompt is required"
        );
    }

    if (options.raw && options.customSystem) {
        throw std::invalid_argument(
            "--system cannot be used with --raw"
        );
    }

    return options;
}

// 加载模型的 EOS 和 Padding 配置
GenerationOptions loadGenerationOptions(
    const fs::path& modelDir,
    const ModelConfig& config,
    const Options& options
) {
    GenerationOptions result;

    result.maxNewTokens = options.maxNewTokens;
    result.eosTokenIds = {config.eosTokenId};
    result.padTokenId = config.eosTokenId;

    const fs::path path =
        modelDir / "generation_config.json";

    if (fs::exists(path)) {
        std::ifstream file(path);

        if (!file) {
            throw std::runtime_error(
                "Cannot open generation config"
            );
        }

        nlohmann::json json;

        file >> json;

        if (json.contains("eos_token_id") &&
            !json.at("eos_token_id").is_null()) {

            const auto& eos = json.at("eos_token_id");

            if (eos.is_array()) {
                result.eosTokenIds =
                    eos.get<std::vector<int64_t>>();

            } else {
                result.eosTokenIds = {
                    eos.get<int64_t>()
                };
            }
        }

        if (json.contains("pad_token_id") &&
            !json.at("pad_token_id").is_null()) {
            result.padTokenId =
                json.at("pad_token_id").get<int64_t>();
        }
    }

    if (options.ignoreEos) {
        result.eosTokenIds.clear();
    }

    return result;
}

// 根据输入长度与生成长度计算 KV Cache 容量
int64_t resolveCapacity(
    int64_t promptLength,
    const ModelConfig& config,
    const Options& options
) {
    const int64_t limit =
        config.maxPositionEmbeddings;

    if (promptLength <= 0 ||
        promptLength > limit) {
        throw std::invalid_argument(
            "Invalid prompt length"
        );
    }

    // 最后一个生成 Token 不需要再写入 KV Cache
    const int64_t extra =
        options.maxNewTokens > 0
        ? options.maxNewTokens - 1
        : 0;

    if (extra > limit - promptLength) {
        throw std::invalid_argument(
            "Generation exceeds model context limit"
        );
    }

    const int64_t required =
        promptLength + extra;

    const int64_t capacity =
        options.maxSeqLen == 0
        ? required
        : options.maxSeqLen;

    if (capacity < required ||
        capacity > limit) {
        throw std::invalid_argument(
            "Invalid KV cache capacity"
        );
    }

    return capacity;
}

int runInference(const Options& options) {
    const fs::path modelDir(options.modelDir);

    const std::string configPath =
        (modelDir / "config.json").string();

    const std::string weightsPath =
        (modelDir / "model.safetensors").string();

    const std::string tokenizerPath =
        (modelDir / "tokenizer.json").string();

    // 1. 加载模型配置
    const ModelConfig config =
        loadModelConfig(configPath);

    // 2. 创建 CPU Tokenizer
    QwenTokenizer tokenizer(tokenizerPath);

    if (tokenizer.vocabSize() >
        static_cast<std::size_t>(config.vocabSize)) {
        throw std::runtime_error(
            "Tokenizer vocabulary exceeds model vocabulary"
        );
    }

    // 3. 构造输入文本
    const std::string prompt =
        options.raw
        ? options.prompt
        : formatQwenChatPrompt(
            options.prompt,
            options.systemPrompt
        );

    const auto inputIds = tokenizer.encode(prompt);

    const int64_t promptLength =
        static_cast<int64_t>(inputIds.size());

    // 4. 计算 KV Cache 容量
    const int64_t capacity = resolveCapacity(
        promptLength,
        config,
        options
    );

    const auto generationOptions =
        loadGenerationOptions(
            modelDir,
            config,
            options
        );

    // 5. 加载原生 CUDA 模型
    NativeModel model(
        configPath,
        weightsPath,
        capacity,
        Device::cuda(options.device)
    );

    // 6. 创建 CPU INT64 输入 Tensor
    Tensor input(
        {1, promptLength},
        DType::INT64,
        Device::cpu()
    );

    std::copy(
        inputIds.begin(),
        inputIds.end(),
        static_cast<int64_t*>(input.data())
    );

    // 7. 调用原生 Greedy Generator
    GreedyGenerator generator(
        model,
        1,
        promptLength,
        generationOptions
    );

    Tensor generated = generator.generate(input);

    // 8. 提取生成的 Token ID
    std::vector<int64_t> outputIds;

    if (generated.numel() > 0) {
        const auto* data =
            static_cast<const int64_t*>(generated.data());

        outputIds.assign(
            data,
            data + generated.numel()
        );
    }

    // 9. 将生成结果转换为自然语言
    const std::string response =
        tokenizer.decode(outputIds, true);

    // JSON 模式主要用于自动化测试
    if (options.json) {
        nlohmann::json result = {
            {"text", response},
            {"input_ids", inputIds},
            {"output_ids", outputIds},
            {"prompt_tokens", inputIds.size()},
            {"generated_tokens", outputIds.size()},
            {"cache_capacity", capacity},
            {"cache_length", generator.seqLen()},
            {"session_bytes", generator.allocatedBytes()}
        };

        std::cout << result.dump() << '\n';

    } else {
        std::cout << response << '\n';

        std::cerr
            << "\n[Prompt tokens] "
            << inputIds.size()
            << "\n[Generated tokens] "
            << outputIds.size()
            << "\n[KV cache capacity] "
            << capacity
            << "\n[KV cache length] "
            << generator.seqLen()
            << '\n';
    }

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options =
            parseOptions(argc, argv);

        if (options.help) {
            printUsage();
            return 0;
        }

        return runInference(options);

    } catch (const std::exception& error) {
        std::cerr
            << "[FAIL] "
            << error.what()
            << '\n';

        return 1;
    }
}
