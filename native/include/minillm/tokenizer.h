#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace tokenizers {
class Tokenizer;
}

namespace minillm {

class QwenTokenizer {
public:
    explicit QwenTokenizer(const std::string& tokenizerPath);

    ~QwenTokenizer();

    QwenTokenizer(const QwenTokenizer&) = delete;

    QwenTokenizer& operator=(const QwenTokenizer&) = delete;

    // 文本转换为 INT64 Token ID
    std::vector<int64_t> encode(const std::string& text);

    // Token ID 转换为文本
    std::string decode(
        const std::vector<int64_t>& ids,
        bool skipSpecialTokens = true
    );

    // 查询 Tokenizer 的实际词表大小
    std::size_t vocabSize() const noexcept;

    // 查询指定 Token 对应的 ID
    int64_t tokenId(const std::string& token);

    // 判断是否为特殊 Token
    bool isSpecialToken(int64_t id) const noexcept;

private:
    std::unique_ptr<tokenizers::Tokenizer> tokenizer_;

    std::unordered_set<int64_t> specialIds_;

    std::size_t vocabSize_ = 0;
};

// 构造 Qwen 单轮对话 Prompt
std::string formatQwenChatPrompt(
    const std::string& userText,
    const std::string& systemText =
        "You are Qwen, created by Alibaba Cloud. "
        "You are a helpful assistant."
);

}  // namespace minillm
