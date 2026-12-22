#include "minillm/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace minillm;

void require(
    bool condition,
    const std::string& message
) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<typename Function>
void expectRejected(
    const std::string& name,
    Function function
) {
    bool rejected = false;

    try {
        function();
    } catch (const std::exception&) {
        rejected = true;
    }

    require(rejected, "Expected rejection: " + name);

    std::cout << "[PASS] Reject "
              << name << '\n';
}

int main(int argc, char** argv) {
    try {
        require(
            argc == 3,
            "Usage: test_tokenizer tokenizer.json reference.json"
        );

        QwenTokenizer tokenizer(argv[1]);

        std::ifstream file(argv[2]);

        require(
            static_cast<bool>(file),
            "Cannot open reference file"
        );

        nlohmann::json reference;

        file >> reference;

        require(
            tokenizer.vocabSize() ==
                reference.at("vocab_size").get<std::size_t>(),
            "Vocabulary size mismatch"
        );

        std::cout << "[PASS] Vocabulary size: "
                  << tokenizer.vocabSize() << '\n';

        // 验证 Encode 和 Decode
        for (const auto& test : reference.at("cases")) {
            const std::string name =
                test.at("name").get<std::string>();

            const std::string text =
                test.at("text").get<std::string>();

            const auto expectedIds =
                test.at("ids").get<std::vector<int64_t>>();

            const auto actualIds = tokenizer.encode(text);

            require(
                actualIds == expectedIds,
                "Encode mismatch: " + name
            );

            require(
                tokenizer.decode(actualIds, false) ==
                    test.at("decoded_raw").get<std::string>(),
                "Raw decode mismatch: " + name
            );

            require(
                tokenizer.decode(actualIds, true) ==
                    test.at("decoded_clean").get<std::string>(),
                "Clean decode mismatch: " + name
            );

            std::cout << "[PASS] "
                      << name
                      << " tokens=" << actualIds.size()
                      << '\n';
        }

        // 验证 Qwen Chat Template
        for (const auto& test : reference.at("chat_cases")) {
            const std::string user =
                test.at("user").get<std::string>();

            const std::string prompt =
                test.at("system").is_null()
                ? formatQwenChatPrompt(user)
                : formatQwenChatPrompt(
                    user,
                    test.at("system").get<std::string>()
                );

            require(
                prompt ==
                    test.at("prompt").get<std::string>(),
                "Chat template mismatch"
            );

            require(
                tokenizer.encode(prompt) ==
                    test.at("ids").get<std::vector<int64_t>>(),
                "Chat token IDs mismatch"
            );

            std::cout << "[PASS] Chat template\n";
        }

        // 验证 Qwen 特殊 Token
        require(
            tokenizer.tokenId("<|endoftext|>") == 151643,
            "Incorrect endoftext ID"
        );

        require(
            tokenizer.tokenId("<|im_start|>") == 151644,
            "Incorrect im_start ID"
        );

        require(
            tokenizer.tokenId("<|im_end|>") == 151645,
            "Incorrect im_end ID"
        );

        require(
            tokenizer.isSpecialToken(151643) &&
            tokenizer.isSpecialToken(151644) &&
            tokenizer.isSpecialToken(151645),
            "Incorrect special token identification"
        );

        require(
            tokenizer.decode(
                {151643, 151644, 151645}, true
            ).empty(),
            "Special token filtering failed"
        );

        std::cout << "[PASS] Special tokens\n";

        // 验证异常输入
        expectRejected("negative token ID", [&] {
            tokenizer.decode({-1});
        });

        expectRejected("excessive token ID", [&] {
            tokenizer.decode({
                static_cast<int64_t>(tokenizer.vocabSize())
            });
        });

        expectRejected("missing tokenizer file", [&] {
            QwenTokenizer missing(
                std::string(argv[1]) + ".missing"
            );
        });

        std::cout
            << "[PASS] All native tokenizer tests passed\n";

        return 0;

    } catch (const std::exception& error) {
        std::cerr << "[FAIL] "
                  << error.what()
                  << '\n';

        return 1;
    }
}
