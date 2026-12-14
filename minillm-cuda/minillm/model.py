import torch
import torch.nn.functional as F

from .model_ops import linear, rms_norm, build_rope_cache
from .kv_cache import KVCache
from .decoder_layer import decoder_layer


class MiniLLM:

    def __init__(self, weights, max_seq_len=8192):
        self.weights = weights
        self.config = weights.config
        self.device = weights.embed_tokens.device
        self.dtype = weights.embed_tokens.dtype
        self.max_seq_len = max_seq_len

        if not 1 <= max_seq_len <= self.config.max_position_embeddings:
            raise ValueError("Invalid max_seq_len")

        # 预计算 RoPE 位置编码表
        self.rope_cos, self.rope_sin = build_rope_cache(
            max_seq_len,
            self.config.head_dim,
            self.config.rope_theta,
            device=self.device,
            dtype=self.dtype,
        )

    def create_cache(self, batch_size):
        return KVCache(
            num_layers=self.config.num_hidden_layers,
            batch_size=batch_size,
            num_kv_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            max_seq_len=self.max_seq_len,
            device=self.device,
            dtype=self.dtype,
        )

    def _validate_input(self, input_ids):
        if input_ids.ndim != 2:
            raise ValueError("Input must have shape [B,S]")

        B, S = input_ids.shape

        if B == 0 or S == 0:
            raise ValueError("Empty input")

        if input_ids.dtype != torch.long:
            raise ValueError("Input must be int64")

        if input_ids.device != self.device:
            raise ValueError("Invalid input device")

        if S > self.max_seq_len:
            raise ValueError("Sequence length exceeds capacity")

    def _forward_layers(self, X, cache, *, is_prefill):
        # 顺序执行全部 Transformer Layer
        for layer_idx, layer_weights in enumerate(
            self.weights.layers
        ):
            X = decoder_layer(
                X,
                layer_weights,
                self.config,
                cache,
                layer_idx,
                self.rope_cos,
                self.rope_sin,
                is_prefill=is_prefill,
            )

        return X

    def _project_logits(self, X, return_all_logits):
        # 生成任务只需要最后一个 Token
        if not return_all_logits:
            X = X[:, -1:, :].contiguous()

        # Final RMSNorm
        X = rms_norm(
            X,
            self.weights.final_norm,
            self.config.rms_norm_eps,
        )

        # LM Head
        return linear(X, self.weights.lm_head)

    @torch.inference_mode()
    def prefill(self, input_ids, *, return_all_logits=False):
        self._validate_input(input_ids)

        B, S = input_ids.shape

        # 创建本次推理独立的 KV Cache
        cache = self.create_cache(B)

        # Token Embedding
        X = F.embedding(
            input_ids,
            self.weights.embed_tokens,
        ).contiguous()

        # 执行全部24层 Transformer
        X = self._forward_layers(
            X,
            cache,
            is_prefill=True,
        )

        # Final RMSNorm + LM Head
        logits = self._project_logits(
            X,
            return_all_logits,
        )

        return logits, cache

    @torch.inference_mode()
    def decode(self, input_ids, cache):
        self._validate_input(input_ids)

        B, S = input_ids.shape

        if S != 1:
            raise ValueError("Decode requires exactly one token")

        if not isinstance(cache, KVCache):
            raise ValueError("Invalid KV Cache")

        # 在所有 Layer 开始计算前读取全局 Cache 长度
        start_pos = cache.seq_len

        if start_pos == 0:
            raise ValueError("Decode requires non-empty cache")

        if start_pos + 1 > self.max_seq_len:
            raise ValueError("KV Cache capacity exceeded")

        K, V = cache.get(0)

        if K.shape[0] != B:
            raise ValueError("Cache batch size mismatch")

        # Token Embedding
        X = F.embedding(
            input_ids,
            self.weights.embed_tokens,
        ).contiguous()

        # 执行全部24层 Transformer
        X = self._forward_layers(
            X,
            cache,
            is_prefill=False,
        )

        # Final RMSNorm + LM Head
        logits = self._project_logits(
            X,
            return_all_logits=False,
        )

        return logits
