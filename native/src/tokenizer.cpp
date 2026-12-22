#include "minillm/tokenizer.h"

#include <tokenizers_cpp.h>
#include <nlohmann/json.hpp>

#include <fstream>
#include <iterator>
#include <stdexcept>

namespace minillm {

namespace {

std::string readFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary);

    if (!file) {
        throw std::runtime_error(
            "Cannot open tokenizer file: " + path
        );
    }

    std::string content(
        (std::istreambuf_iterator<char>(file)),
        std::istreambuf_iterator<char>()
    );

    if (content.empty()) {
        throw std::runtime_error(
            "Tokenizer file is empty"
        );
    }

    return content;
}

}  // namespace

QwenTokenizer::QwenTokenizer(
    const std::string& tokenizerPath
) {
    const std::string blob = readFile(tokenizerPath);

    // 读取特殊 Token 信息
    const auto config = nlohmann::json::parse(blob);

    if (config.at("model").at("type") != "BPE") {
        throw std::runtime_error(
            "Expected a BPE tokenizer"
        );
    }

    for (const auto& token : config.at("added_tokens")) {
        if (token.value("special", false)) {
            specialIds_.insert(
                token.at("id").get<int64_t>()
            );
        }
    }

    // 创建 Hugging Face 原生 Tokenizer
    tokenizer_ = tokenizers::Tokenizer::FromBlobJSON(blob);

    if (!tokenizer_) {
        throw std::runtime_error(
            "Failed to create tokenizer"
        );
    }

    vocabSize_ = tokenizer_->GetVocabSize();

    if (vocabSize_ == 0) {
        throw std::runtime_error(
            "Invalid tokenizer vocabulary"
        );
    }
}

QwenTokenizer::~QwenTokenizer() = default;

std::vector<int64_t> QwenTokenizer::encode(
    const std::string& text
) {
    if (text.empty()) {
        return {};
    }

    const auto ids = tokenizer_->Encode(text);

    // 与原生 Runtime 的 INT64 Token ID 接口保持一致
    return std::vector<int64_t>(
        ids.begin(),
        ids.end()
    );
}

std::string QwenTokenizer::decode(
    const std::vector<int64_t>& ids,
    bool skipSpecialTokens
) {
    std::vector<int32_t> filtered;

    filtered.reserve(ids.size());

    for (const int64_t id : ids) {
        if (id < 0 ||
            static_cast<uint64_t>(id) >= vocabSize_) {
            throw std::out_of_range(
                "Invalid tokenizer token ID"
            );
        }

        if (skipSpecialTokens && isSpecialToken(id)) {
            continue;
        }

        filtered.push_back(
            static_cast<int32_t>(id)
        );
    }

    if (filtered.empty()) {
        return {};
    }

    return tokenizer_->Decode(filtered);
}

std::size_t QwenTokenizer::vocabSize() const noexcept {
    return vocabSize_;
}

int64_t QwenTokenizer::tokenId(
    const std::string& token
) {
    return tokenizer_->TokenToId(token);
}

bool QwenTokenizer::isSpecialToken(
    int64_t id
) const noexcept {
    return specialIds_.count(id) != 0;
}

std::string formatQwenChatPrompt(
    const std::string& userText,
    const std::string& systemText
) {
    return
        "<|im_start|>system\n" +
        systemText +
        "<|im_end|>\n"
        "<|im_start|>user\n" +
        userText +
        "<|im_end|>\n"
        "<|im_start|>assistant\n";
}

}  // namespace minillm
