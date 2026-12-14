import torch


class KVCache:

    def __init__(
        self,
        num_layers,
        batch_size,
        num_kv_heads,
        head_dim,
        max_seq_len,
        device="cuda",
        dtype=torch.float16,
    ):

        if min(
            num_layers,
            batch_size,
            num_kv_heads,
            head_dim,
            max_seq_len,
        ) <= 0:

            raise ValueError(
                "Cache dimensions must be positive"
            )

        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

        self.device = torch.device(device)

        if (
            self.device.type == "cuda"
            and self.device.index is None
        ):

            self.device = torch.device(
                "cuda",
                torch.cuda.current_device(),
            )

        self.dtype = dtype

        # 每一层独立维护 K、V Cache
        self.entries = [
            None for _ in range(num_layers)
        ]

    # ========================================================
    # 检查 Layer 下标
    # ========================================================

    def check_layer(self, layer_idx):

        if not 0 <= layer_idx < self.num_layers:

            raise IndexError(
                "Invalid layer index"
            )

    # ========================================================
    # 获取指定 Layer 的有效缓存长度
    # ========================================================

    def layer_length(self, layer_idx):

        self.check_layer(layer_idx)

        entry = self.entries[layer_idx]

        if entry is None:

            return 0

        return entry[0].shape[2]

    # ========================================================
    # 获取整个模型的有效缓存长度
    #
    # 仅在所有 Layer 完成当前推理步骤后调用
    # ========================================================

    @property
    def seq_len(self):

        lengths = [
            self.layer_length(i)
            for i in range(self.num_layers)
        ]

        if len(set(lengths)) != 1:

            raise RuntimeError(
                "KV Cache layer lengths are inconsistent"
            )

        return lengths[0]

    # ========================================================
    # 检查输入 K、V
    # ========================================================

    def validate(self, K, V):

        if K.ndim != 4 or V.ndim != 4:

            raise ValueError(
                "K and V must use BHSD layout"
            )

        if K.shape != V.shape:

            raise ValueError(
                "K and V shapes must match"
            )

        B, H, S, D = K.shape

        if (
            B != self.batch_size
            or H != self.num_kv_heads
            or D != self.head_dim
            or S <= 0
        ):

            raise ValueError(
                "Invalid KV Cache input shape"
            )

        if (
            K.dtype != self.dtype
            or V.dtype != self.dtype
        ):

            raise ValueError(
                "Invalid KV Cache dtype"
            )

        if (
            K.device != self.device
            or V.device != self.device
        ):

            raise ValueError(
                "Invalid KV Cache device"
            )

    # ========================================================
    # 更新指定 Layer 的 KV Cache
    #
    # Prefill：首次写入完整序列
    # Decode：沿 S 方向追加新 Token
    # ========================================================

    def update(self, layer_idx, K, V):

        self.check_layer(layer_idx)

        self.validate(K, V)

        old_len = self.layer_length(
            layer_idx
        )

        new_len = old_len + K.shape[2]

        if new_len > self.max_seq_len:

            raise ValueError(
                "KV Cache capacity exceeded"
            )

        entry = self.entries[layer_idx]

        if entry is None:

            # 首次写入
            K_cache = K.contiguous()
            V_cache = V.contiguous()

        else:

            # 追加新 Token
            old_K, old_V = entry

            K_cache = torch.cat(
                [old_K, K],
                dim=2,
            )

            V_cache = torch.cat(
                [old_V, V],
                dim=2,
            )

        self.entries[layer_idx] = (
            K_cache,
            V_cache,
        )

        return K_cache, V_cache

    # ========================================================
    # 获取指定 Layer 的完整 KV Cache
    # ========================================================

    def get(self, layer_idx):

        self.check_layer(layer_idx)

        entry = self.entries[layer_idx]

        if entry is None:

            raise RuntimeError(
                "KV Cache layer is empty"
            )

        return entry

    # ========================================================
    # 获取当前有效 KV Cache 数据量
    # ========================================================

    @property
    def memory_bytes(self):

        total = 0

        for entry in self.entries:

            if entry is not None:

                K, V = entry

                total += (
                    K.numel() * K.element_size()
                    + V.numel() * V.element_size()
                )

        return total

    # ========================================================
    # 清空所有 Layer 的缓存
    # ========================================================

    def reset(self):

        self.entries = [
            None for _ in range(
                self.num_layers
            )
        ]
