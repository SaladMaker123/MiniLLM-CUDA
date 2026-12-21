#include "minillm/decoder_layer.h"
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

// 检查 Tensor 的 Shape、类型和设备
void checkTensor(
    const Tensor& tensor,
    const std::vector<int64_t>& shape,
    const CudaContext& context)
{
    require(
        tensor.shape() == shape &&
        tensor.dtype() == DType::FP16 &&
        tensor.device() == context.device() &&
        tensor.isContiguous() &&
        tensor.data() != nullptr,
        "Invalid Decoder Layer tensor");
}

// 临时修改 Shape，执行操作后恢复
// 不修改底层显存地址
template<typename F>
void withShape(
    Tensor& tensor,
    std::vector<int64_t> shape,
    F&& function)
{
    const auto original = tensor.shape();

    tensor.reshape(std::move(shape));

    try {
        function();
    }
    catch (...) {
        tensor.reshape(original);
        throw;
    }

    tensor.reshape(original);
}

} // namespace

void decoderLayer(
    Tensor& hiddenStates,
    const LayerWeights& weights,
    const ModelConfig& config,
    KVCache& cache,
    int64_t layerIndex,
    DecoderLayerWorkspace& ws,
    bool isPrefill,
    const CudaContext& context)
{
    const int64_t B = ws.batchSize();
    const int64_t S = ws.seqLen();

    const int64_t H = config.hiddenSize;
    const int64_t I = config.intermediateSize;

    const int64_t HQ = config.numAttentionHeads;
    const int64_t HKV = config.numKeyValueHeads;
    const int64_t D = config.headDim;

    require(
        H > 0 && I > 0 &&
        HQ > 0 && HKV > 0 &&
        D == 64 &&
        H % HQ == 0 &&
        H / HQ == D &&
        HQ % HKV == 0,
        "Invalid Decoder Layer configuration");

    const int64_t KV = HKV * D;
    const int64_t M = B * S;

    const float eps =
        static_cast<float>(config.rmsNormEps);

    require(
        eps > 0 && std::isfinite(eps),
        "Invalid RMSNorm epsilon");

    require(
        ws.device() == context.device() &&
        ws.stream() == context.stream(),
        "Decoder Layer context mismatch");

    require(
        cache.batchSize() == B &&
        cache.capacity() == ws.cacheCapacity() &&
        cache.numLayers() == config.numHiddenLayers,
        "Decoder Layer cache mismatch");

    require(
        layerIndex >= 0 &&
        layerIndex < cache.numLayers(),
        "Invalid Decoder Layer index");

    require(
        cache.stepActive(),
        "KV Cache step is not active");

    const int64_t startPos = cache.seqLen();

    require(
        cache.layerLength(layerIndex) == startPos,
        "Layer cache has already been updated");

    require(
        S <= cache.capacity() - startPos,
        "Decoder Layer cache capacity exceeded");

    if (layerIndex > 0) {
        require(
            cache.layerLength(layerIndex - 1) ==
                startPos + S,
            "Incorrect Decoder Layer execution order");
    }

    if (isPrefill) {
        require(
            startPos == 0,
            "Prefill requires empty KV Cache");
    }
    else {
        require(
            S == 1 && startPos > 0,
            "Invalid Decode input");
    }

    // 检查输入和权重
    checkTensor(hiddenStates, {B, S, H}, context);

    checkTensor(weights.inputLayerNorm, {H}, context);
    checkTensor(weights.postAttentionLayerNorm, {H}, context);

    checkTensor(weights.qWeight, {H, H}, context);
    checkTensor(weights.qBias, {H}, context);

    checkTensor(weights.kWeight, {KV, H}, context);
    checkTensor(weights.kBias, {KV}, context);

    checkTensor(weights.vWeight, {KV, H}, context);
    checkTensor(weights.vBias, {KV}, context);

    checkTensor(weights.oWeight, {H, H}, context);

    checkTensor(weights.gateWeight, {I, H}, context);
    checkTensor(weights.upWeight, {I, H}, context);
    checkTensor(weights.downWeight, {H, I}, context);

    checkTensor(
        cache.key(layerIndex),
        {B, HKV, cache.capacity(), D},
        context);

    checkTensor(
        cache.value(layerIndex),
        {B, HKV, cache.capacity(), D},
        context);

    // Workspace 由外部提前分配
    checkTensor(ws.norm, {B, S, H}, context);
    checkTensor(ws.gate, {B, S, I}, context);
    checkTensor(ws.cos, {M, D / 2}, context);
    checkTensor(ws.sin, {M, D / 2}, context);

    const Tensor* intermediates[] = {
        &ws.norm,
        &ws.qLinear, &ws.kLinear, &ws.vLinear,
        &ws.qRope, &ws.kRope,
        &ws.qHeads, &ws.kHeads, &ws.vHeads,
        &ws.attention, &ws.merged, &ws.projected,
        &ws.gate, &ws.up, &ws.activated,
        &ws.cos, &ws.sin
    };

    for (const Tensor* tensor : intermediates) {
        require(
            hiddenStates.data() != tensor->data(),
            "Hidden States aliases workspace");
    }

    // ========================================================
    // 1. Input RMSNorm
    // ========================================================

    ops::rmsNorm(
        hiddenStates,
        weights.inputLayerNorm,
        ws.norm,
        eps,
        context);

    // ========================================================
    // 2. Q/K/V Linear Projection
    // ========================================================

    ops::linear(
        ws.norm,
        weights.qWeight,
        &weights.qBias,
        ws.qLinear,
        ws.scratch,
        context);

    ops::linear(
        ws.norm,
        weights.kWeight,
        &weights.kBias,
        ws.kLinear,
        ws.scratch,
        context);

    ops::linear(
        ws.norm,
        weights.vWeight,
        &weights.vBias,
        ws.vLinear,
        ws.scratch,
        context);

    // ========================================================
    // 3. RoPE
    // ========================================================

    withShape(ws.qLinear, {M, HQ, D}, [&] {
        withShape(ws.kLinear, {M, HKV, D}, [&] {

            ops::rope(
                ws.qLinear,
                ws.kLinear,
                ws.cos,
                ws.sin,
                ws.qRope,
                ws.kRope,
                context);

        });
    });

    // ========================================================
    // 4. 更新 KV Cache 并执行 Attention
    // ========================================================

    auto runAttention = [&](
        const Tensor& Q,
        const Tensor& K,
        const Tensor& V)
    {
        // 将本轮 K、V 追加到当前层 Cache
        cache.append(layerIndex, K, V, context);

        if (isPrefill) {
            // Prefill 使用紧凑的当前序列
            ops::prefillAttention(
                Q, K, V,
                ws.attention,
                true,
                context);
        }
        else {
            // Decode 使用固定容量 Cache 中的有效区间
            ops::decodeAttentionCached(
                Q,
                cache.key(layerIndex),
                cache.value(layerIndex),
                ws.attention,
                cache.layerLength(layerIndex),
                ws.scratch,
                context);
        }
    };

    if (S == 1) {

        // S=1 时，BSHD 与 BHSD 数据顺序一致
        // 直接 Reshape，不执行额外数据搬运
        withShape(ws.qRope, {B, HQ, S, D}, [&] {
            withShape(ws.kRope, {B, HKV, S, D}, [&] {
                withShape(ws.vLinear, {B, HKV, S, D}, [&] {

                    runAttention(
                        ws.qRope,
                        ws.kRope,
                        ws.vLinear);

                });
            });
        });
    }
    else {
        // Prefill：执行实际布局转换
        withShape(ws.qRope, {B, S, HQ, D}, [&] {

            ops::bshdToBhsd(
                ws.qRope, ws.qHeads, context);

        });

        withShape(ws.kRope, {B, S, HKV, D}, [&] {

            ops::bshdToBhsd(
                ws.kRope, ws.kHeads, context);

        });

        withShape(ws.vLinear, {B, S, HKV, D}, [&] {

            ops::bshdToBhsd(
                ws.vLinear, ws.vHeads, context);

        });

        runAttention(
            ws.qHeads,
            ws.kHeads,
            ws.vHeads);
    }

    // ========================================================
    // 5. 合并 Attention Heads + O Projection
    // ========================================================

    if (S == 1) {

        // 无需实际转置
        withShape(ws.attention, {B, S, H}, [&] {

            ops::linear(
                ws.attention,
                weights.oWeight,
                nullptr,
                ws.projected,
                ws.scratch,
                context);

        });
    }
    else {

        withShape(ws.merged, {B, S, HQ, D}, [&] {

            ops::bhsdToBshd(
                ws.attention,
                ws.merged,
                context);

        });

        ops::linear(
            ws.merged,
            weights.oWeight,
            nullptr,
            ws.projected,
            ws.scratch,
            context);
    }

    // ========================================================
    // 6. 第一次 Residual Add
    // ========================================================

    ops::residualAdd(
        hiddenStates,
        ws.projected,
        hiddenStates,
        context);

    // ========================================================
    // 7. Post Attention RMSNorm
    // ========================================================

    ops::rmsNorm(
        hiddenStates,
        weights.postAttentionLayerNorm,
        ws.norm,
        eps,
        context);

    // ========================================================
    // 8. Gate / Up Projection
    // ========================================================

    ops::linear(
        ws.norm,
        weights.gateWeight,
        nullptr,
        ws.gate,
        ws.scratch,
        context);

    ops::linear(
        ws.norm,
        weights.upWeight,
        nullptr,
        ws.up,
        ws.scratch,
        context);

    // ========================================================
    // 9. SwiGLU
    // ========================================================

    ops::swiGLU(
        ws.gate,
        ws.up,
        ws.activated,
        context);

    // ========================================================
    // 10. Down Projection
    // ========================================================

    ops::linear(
        ws.activated,
        weights.downWeight,
        nullptr,
        ws.projected,
        ws.scratch,
        context);

    // ========================================================
    // 11. 第二次 Residual Add
    // ========================================================

    ops::residualAdd(
        hiddenStates,
        ws.projected,
        hiddenStates,
        context);
}

} // namespace minillm
