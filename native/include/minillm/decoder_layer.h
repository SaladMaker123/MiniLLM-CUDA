#pragma once

#include "minillm/model_weights.h"
#include "minillm/kv_cache.h"
#include "minillm/decoder_layer_workspace.h"

namespace minillm {

// 执行一层完整的 Transformer Decoder
//
// hiddenStates: [B, S, Hidden]
// 支持原地更新 Hidden States
//
// 调用前由外部准备 RoPE 参数并开启 KV Cache Step
void decoderLayer(
    Tensor& hiddenStates,
    const LayerWeights& weights,
    const ModelConfig& config,
    KVCache& cache,
    int64_t layerIndex,
    DecoderLayerWorkspace& workspace,
    bool isPrefill,
    const CudaContext& context
);

} // namespace minillm
