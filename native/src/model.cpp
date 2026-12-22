#include "minillm/model.h"
#include "minillm/operators.h"

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace minillm {
namespace {

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

void checkWeight(
    const Tensor& tensor,
    const std::vector<int64_t>& shape,
    Device device)
{
    require(
        tensor.shape() == shape &&
        tensor.dtype() == DType::FP16 &&
        tensor.device() == device &&
        tensor.isContiguous() &&
        tensor.data() != nullptr,
        "Invalid model weight");
}

int64_t checkSessionDimensions(
    const NativeModel& model,
    int64_t B,
    int64_t S)
{
    require(
        B > 0 &&
        S > 0 &&
        S <= model.capacity(),
        "Invalid inference session dimensions");

    return B;
}

} // namespace

// ============================================================
// NativeModel
// ============================================================

NativeModel::NativeModel(
    ModelWeights weights,
    int64_t maxSeqLen)
    : context_(weights.embedTokens.device()),
      weights_(std::move(weights)),
      rope_(
          weights_.config,
          maxSeqLen,
          context_.device())
{
    const auto& c = weights_.config;

    require(
        c.vocabSize > 0 &&
        c.hiddenSize > 0 &&
        c.intermediateSize > 0 &&
        c.numHiddenLayers > 0 &&
        c.numAttentionHeads > 0 &&
        c.numKeyValueHeads > 0 &&
        c.headDim == 64 &&
        c.hiddenSize % c.numAttentionHeads == 0 &&
        c.hiddenSize / c.numAttentionHeads == c.headDim &&
        c.numAttentionHeads % c.numKeyValueHeads == 0,
        "Invalid model configuration");

    require(
        std::isfinite(c.rmsNormEps) &&
        c.rmsNormEps > 0,
        "Invalid model RMSNorm epsilon");

    require(
        weights_.layers.size() ==
            static_cast<std::size_t>(c.numHiddenLayers),
        "Incorrect model layer count");

    checkWeight(
        weights_.embedTokens,
        {c.vocabSize, c.hiddenSize},
        context_.device());

    checkWeight(
        weights_.finalNorm,
        {c.hiddenSize},
        context_.device());

    checkWeight(
        weights_.lmHead(),
        {c.vocabSize, c.hiddenSize},
        context_.device());
}

NativeModel::NativeModel(
    const std::string& configPath,
    const std::string& weightsPath,
    int64_t maxSeqLen,
    Device device)
    : NativeModel(
          loadModelWeights(
              configPath,
              weightsPath,
              device),
          maxSeqLen)
{
}

const ModelConfig& NativeModel::config() const noexcept
{
    return weights_.config;
}

const ModelWeights& NativeModel::weights() const noexcept
{
    return weights_;
}

const RopeTable& NativeModel::rope() const noexcept
{
    return rope_;
}

const CudaContext& NativeModel::context() const noexcept
{
    return context_;
}

int64_t NativeModel::capacity() const noexcept
{
    return rope_.capacity();
}

// ============================================================
// InferenceSession：提前申请推理空间
// ============================================================

InferenceSession::InferenceSession(
    const NativeModel& model,
    int64_t batchSize,
    int64_t promptLength)
    : model_(model),
      batchSize_(
          checkSessionDimensions(
              model, batchSize, promptLength)),
      promptLength_(promptLength),

      cache_(
          model.config(),
          batchSize,
          model.capacity(),
          model.context()),

      prefillWorkspace_(
          model.config(),
          batchSize,
          promptLength,
          model.capacity(),
          model.context()),

      decodeWorkspace_(
          model.config(),
          batchSize,
          1,
          model.capacity(),
          model.context())
{
    const auto& c = model_.config();

    const auto device = model_.context().device();

    const int64_t B = batchSize_;
    const int64_t S = promptLength_;
    const int64_t H = c.hiddenSize;
    const int64_t V = c.vocabSize;

    prefillHidden_ = Tensor(
        {B, S, H}, DType::FP16, device);

    decodeHidden_ = Tensor(
        {B, 1, H}, DType::FP16, device);

    lastHidden_ = Tensor(
        {B, 1, H}, DType::FP16, device);

    finalNorm_ = Tensor(
        {B, 1, H}, DType::FP16, device);

    logits_ = Tensor(
        {B, 1, V}, DType::FP16, device);

    lmScratch_ = Buffer(
        ops::linearWorkspaceBytes(B, V, H),
        device);
}

// ============================================================
// 完整模型前向计算
// ============================================================

const Tensor& InferenceSession::forward(
    const Tensor& inputIds,
    Tensor& hidden,
    DecoderLayerWorkspace& workspace,
    bool isPrefill)
{
    const auto& config = model_.config();
    const auto& weights = model_.weights();
    const auto& ctx = model_.context();

    const int64_t B = batchSize_;
    const int64_t S = workspace.seqLen();

    require(
        inputIds.shape() ==
            std::vector<int64_t>{B, S},
        "Invalid model input shape");

    require(
        inputIds.dtype() == DType::INT64 &&
        inputIds.device() == ctx.device() &&
        inputIds.isContiguous() &&
        inputIds.data() != nullptr,
        "Invalid model input tensor");

    const int64_t startPos = cache_.seqLen();

    require(
        !cache_.stepActive(),
        "KV Cache step already active");

    require(
        S <= capacity() - startPos,
        "Model cache capacity exceeded");

    if (isPrefill) {
        require(
            startPos == 0,
            "Prefill requires empty cache");
    }
    else {
        require(
            startPos > 0 && S == 1,
            "Decode requires non-empty cache");
    }

    cache_.beginStep(S);

    try {
        // ====================================================
        // 1. Token Embedding
        // ====================================================

        ops::embedding(
            inputIds,
            weights.embedTokens,
            hidden,
            ctx);

        // ====================================================
        // 2. 当前推理步骤的 RoPE 参数
        // 24 层共用，只提取一次
        // ====================================================

        model_.rope().gather(
            startPos,
            B,
            S,
            workspace.cos,
            workspace.sin,
            ctx);

        // ====================================================
        // 3. 顺序执行全部 Transformer Layer
        // ====================================================

        for (int64_t layer = 0;
             layer < config.numHiddenLayers;
             ++layer) {

            decoderLayer(
                hidden,
                weights.layers[
                    static_cast<std::size_t>(layer)],
                config,
                cache_,
                layer,
                workspace,
                isPrefill,
                ctx);
        }

        // ====================================================
        // 4. 提取最后一个 Token
        // ====================================================

        const Tensor* last = &hidden;

        if (S > 1) {
            ops::lastToken(
                hidden,
                lastHidden_,
                ctx);

            last = &lastHidden_;
        }

        // ====================================================
        // 5. Final RMSNorm
        // ====================================================

        ops::rmsNorm(
            *last,
            weights.finalNorm,
            finalNorm_,
            static_cast<float>(config.rmsNormEps),
            ctx);

        // ====================================================
        // 6. LM Head
        // [B,1,H] -> [B,1,Vocab]
        // ====================================================

        ops::linear(
            finalNorm_,
            weights.lmHead(),
            nullptr,
            logits_,
            lmScratch_,
            ctx);

        // 全部层的缓存更新完成后提交逻辑长度
        cache_.commitStep();
    }
    catch (...) {
        cache_.abortStep();
        throw;
    }

    // 不在 forward 内部同步 Stream
    return logits_;
}

const Tensor& InferenceSession::prefill(
    const Tensor& inputIds)
{
    return forward(
        inputIds,
        prefillHidden_,
        prefillWorkspace_,
        true);
}

const Tensor& InferenceSession::decode(
    const Tensor& inputIds)
{
    return forward(
        inputIds,
        decodeHidden_,
        decodeWorkspace_,
        false);
}

void InferenceSession::reset() noexcept
{
    cache_.reset();
}

int64_t InferenceSession::batchSize() const noexcept
{
    return batchSize_;
}

int64_t InferenceSession::promptLength() const noexcept
{
    return promptLength_;
}

int64_t InferenceSession::capacity() const noexcept
{
    return model_.capacity();
}

int64_t InferenceSession::seqLen() const noexcept
{
    return cache_.seqLen();
}

const KVCache& InferenceSession::cache() const noexcept
{
    return cache_;
}

const CudaContext& InferenceSession::context() const noexcept
{
    return model_.context();
}

std::size_t InferenceSession::allocatedBytes() const noexcept
{
    return
        cache_.allocatedBytes() +
        prefillWorkspace_.allocatedBytes() +
        decodeWorkspace_.allocatedBytes() +
        prefillHidden_.nbytes() +
        decodeHidden_.nbytes() +
        lastHidden_.nbytes() +
        finalNorm_.nbytes() +
        logits_.nbytes() +
        lmScratch_.bytes();
}

} // namespace minillm
