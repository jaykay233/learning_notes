"""DeepSeek-V4.1-Flash 结构配置（对齐 HF `text_config` / `vision_config`）。

来源：https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/config.json
不加载权重；仅描述模块形状与层拓扑。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import List, Literal, Sequence, Tuple

Csa2Mode = Literal["swa_only", "full", "reindex", "reuse"]


@dataclass
class DeepseekV41FlashConfig:
    # --- identity ---
    model_type: str = "deepseek_v41_text"
    vocab_size: int = 129280
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2
    image_token_id: int = 129264

    # --- backbone ---
    hidden_size: int = 5120
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    hidden_act: str = "silu"
    swiglu_limit: float = 10.0
    rms_norm_eps: float = 1e-20
    max_position_embeddings: int = 1_048_576
    rope_theta: float = 10000.0
    initializer_range: float = 0.02

    # --- MoE ---
    moe_intermediate_size: int = 2304
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    routed_scaling_factor: float = 1.5
    norm_topk_prob: bool = True

    # --- CSA2 / SWA / CED ---
    sliding_window: int = 128
    # HF 列表含末尾 3 个 nextn 占位 0；主干只用前 num_hidden_layers 项
    compress_ratios: Tuple[int, ...] = (
        0,
        0,
        *([2] * 18),
        *([1] * 20),
    )
    kv_source_layer_ids: Tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: Tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8

    # --- mHC ---
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    # --- Engram ---
    engram_layer_ids: Tuple[int, ...] = (1, 14)
    engram_max_ngram_size: int = 4
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    # 结构对齐用压缩词表规模；完整超大表仅在 meta 路径可选
    engram_table_size: int = 99_092
    engram_pad_token_id: int = 2

    # --- DSpark (结构挂载点；骨干 forward 默认不跑 draft) ---
    num_nextn_predict_layers: int = 3
    dspark_block_size: int = 5
    dspark_target_layer_ids: Tuple[int, ...] = (37, 38, 39)
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_num_experts_per_tok: int = 3

    # --- Vision ---
    vision_num_hidden_layers: int = 32
    vision_hidden_size: int = 1024
    vision_num_attention_heads: int = 16
    vision_intermediate_size: int = 2816
    vision_patch_size: int = 14
    vision_downsample_ratio: int = 3
    vision_max_image_tokens: int = 1024

    # CED：前半 encoder
    @property
    def num_encoder_layers(self) -> int:
        return self.num_hidden_layers // 2

    @property
    def nope_head_dim(self) -> int:
        return self.head_dim - self.qk_rope_head_dim

    def layer_mode(self, layer_id: int) -> Csa2Mode:
        ratio = self.compress_ratios[layer_id]
        if ratio == 0:
            return "swa_only"
        if layer_id in self.kv_source_layer_ids:
            return "full"
        if layer_id in self.index_source_layer_ids:
            return "reindex"
        return "reuse"

    def layer_modes(self) -> List[Csa2Mode]:
        return [self.layer_mode(i) for i in range(self.num_hidden_layers)]

    def compress_ratio(self, layer_id: int) -> int:
        r = self.compress_ratios[layer_id]
        return max(int(r), 1)

    def scaled_for_cpu_smoke(self) -> "DeepseekV41FlashConfig":
        """同拓扑缩小：层数/模式/CED/Engram 位点不变，宽与专家数缩小以便 CPU 前向。"""
        return replace(
            self,
            hidden_size=256,
            num_attention_heads=4,
            head_dim=64,
            qk_rope_head_dim=16,
            q_lora_rank=64,
            o_lora_rank=64,
            o_groups=4,
            moe_intermediate_size=128,
            n_routed_experts=8,
            num_experts_per_tok=2,
            index_n_heads=4,
            index_head_dim=32,
            index_topk=8,
            candidate_topk_blocks=4,
            candidate_block_size=4,
            engram_table_size=1024,
            engram_n_heads=2,
            engram_head_dim=32,
            vision_hidden_size=64,
            vision_num_attention_heads=4,
            vision_intermediate_size=128,
            vision_num_hidden_layers=2,
            dspark_n_routed_experts=4,
            dspark_num_experts_per_tok=2,
            dspark_markov_rank=32,
            vocab_size=1024,
        )


def official_config() -> DeepseekV41FlashConfig:
    return DeepseekV41FlashConfig()
