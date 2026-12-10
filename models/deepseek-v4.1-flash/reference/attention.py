"""CSA2 + SWA attention（形状对齐 HF：Q-LoRA / 单 KV head / indexer / o_groups）。"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DeepseekV41FlashConfig, Csa2Mode
from .modules import RMSNorm, RotaryEmbedding, apply_rope


def nonoverlap_compress(x: torch.Tensor, ratio: int) -> torch.Tensor:
    if ratio <= 1:
        return x
    t = x.size(1)
    keep = (t // ratio) * ratio
    if keep == 0:
        raise ValueError(f"seq_len={t} < compress_ratio={ratio}")
    x = x[:, :keep]
    return x.view(x.size(0), keep // ratio, ratio, *x.shape[2:]).mean(dim=2)


class CSA2Attention(nn.Module):
    def __init__(self, cfg: DeepseekV41FlashConfig, layer_id: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = layer_id
        self.mode: Csa2Mode = cfg.layer_mode(layer_id)
        self.compress_ratio = cfg.compress_ratio(layer_id)

        h = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.rope_dim = cfg.qk_rope_head_dim
        self.nope_dim = cfg.nope_head_dim

        # Q path: hidden -> q_lora_rank -> heads*head_dim
        self.q_a = nn.Linear(h, cfg.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps)
        self.q_b = nn.Linear(cfg.q_lora_rank, self.n_heads * self.head_dim, bias=False)

        # MQA KV（1 kv head）：local SWA
        kv_dim = cfg.num_key_value_heads * self.head_dim
        self.kv_a = nn.Linear(h, 2 * kv_dim, bias=False)
        self.kv_norm = RMSNorm(kv_dim, cfg.rms_norm_eps)

        # global / CSA2 main KV（Full 时从 shared_hidden 投影）
        self.global_kv = nn.Linear(h, 2 * kv_dim, bias=False)

        # indexer
        self.index_q = nn.Linear(h, cfg.index_n_heads * cfg.index_head_dim, bias=False)
        self.index_k = nn.Linear(kv_dim, cfg.index_n_heads * cfg.index_head_dim, bias=False)

        # o groups: (n_heads*head_dim) -> o_groups * o_lora_rank -> hidden
        self.o_a = nn.Linear(self.n_heads * self.head_dim, cfg.o_groups * cfg.o_lora_rank, bias=False)
        self.o_b = nn.Linear(cfg.o_groups * cfg.o_lora_rank, h, bias=False)

        self.rope = RotaryEmbedding(self.rope_dim, cfg.rope_theta, cfg.max_position_embeddings)
        self.scale = self.head_dim**-0.5

    def _split_heads(self, x: torch.Tensor, n_heads: int) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, n_heads, -1).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, n, t, d = x.shape
        return x.transpose(1, 2).contiguous().view(b, t, n * d)

    def _sdpa(self, q, k, v, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        return torch.matmul(F.softmax(scores, dim=-1), v)

    def forward(
        self,
        x: torch.Tensor,
        *,
        shared_hidden: Optional[torch.Tensor],
        cache: Dict[str, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, object]]:
        cfg = self.cfg
        b, t, _ = x.shape
        device = x.device
        dtype = x.dtype
        trace: Dict[str, object] = {
            "layer_id": self.layer_id,
            "mode": self.mode,
            "compress_ratio": self.compress_ratio,
        }

        # Q
        q = self.q_b(self.q_norm(self.q_a(x)))
        q = self._split_heads(q, self.n_heads)  # [B,H,T,D]
        cos, sin = self.rope(t, device, dtype)
        q_nope, q_pe = q[..., : self.nope_dim], q[..., self.nope_dim :]
        q_pe = apply_rope(q_pe, cos, sin)
        q = torch.cat([q_nope, q_pe], dim=-1)

        # local SWA KV
        kv = self.kv_a(x)
        k_local, v_local = kv.chunk(2, dim=-1)
        k_local = self.kv_norm(k_local)
        k_local = self._split_heads(k_local, cfg.num_key_value_heads)
        v_local = self._split_heads(v_local, cfg.num_key_value_heads)
        k_nope, k_pe = k_local[..., : self.nope_dim], k_local[..., self.nope_dim :]
        k_pe = apply_rope(k_pe, cos, sin)
        k_local = torch.cat([k_nope, k_pe], dim=-1)
        # broadcast kv heads to n_heads
        if cfg.num_key_value_heads == 1:
            k_local = k_local.expand(-1, self.n_heads, -1, -1)
            v_local = v_local.expand(-1, self.n_heads, -1, -1)

        idx = torch.arange(t, device=device)
        swa = (idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - cfg.sliding_window)
        swa = swa[None, None]
        if attention_mask is not None:
            swa = swa & attention_mask
        swa_out = self._sdpa(q, k_local, v_local, swa)

        if self.mode == "swa_only":
            out = self.o_b(self.o_a(self._merge_heads(swa_out)))
            return out, cache, trace

        # ---- global CSA2 ----
        if self.mode == "full":
            src = shared_hidden if shared_hidden is not None else x
            gkv = self.global_kv(src)
            gk, gv = gkv.chunk(2, dim=-1)
            gk = nonoverlap_compress(gk, self.compress_ratio)
            gv = nonoverlap_compress(gv, self.compress_ratio)
            main_k = self._split_heads(self.kv_norm(gk), cfg.num_key_value_heads)
            main_v = self._split_heads(gv, cfg.num_key_value_heads)
            if cfg.num_key_value_heads == 1:
                main_k = main_k.expand(-1, self.n_heads, -1, -1)
                main_v = main_v.expand(-1, self.n_heads, -1, -1)
            # indexer K from main K (pre-expand mean over heads for projection input)
            indexer_k = self.index_k(gk)  # [B,Tc,index_n*dim]
            indexer_k = self._split_heads(indexer_k, cfg.index_n_heads)
            cache = {"main_k": main_k, "main_v": main_v, "indexer_k": indexer_k, "gk_flat": gk}
            trace["global_source"] = "computed"
        else:
            main_k = cache["main_k"]
            main_v = cache["main_v"]
            indexer_k = cache["indexer_k"]
            gk = cache["gk_flat"]
            trace["global_source"] = "reused"

        tc = main_k.size(2)
        ratio = self.compress_ratio
        q_pos = torch.arange(t, device=device)
        k_pos = torch.arange(tc, device=device)
        visible = k_pos[None, :] <= (q_pos[:, None] // ratio)

        if self.mode in ("full", "reindex"):
            iq = self._split_heads(self.index_q(x), cfg.index_n_heads)  # [B,Hi,T,Di]
            # scores: mean over index heads
            # iq:[B,Hi,T,Di] indexer_k:[B,Hi,Tc,Di] → scores:[B,T,Tc]
            scores = torch.einsum("bhtd,bhcd->btc", iq, indexer_k) / (cfg.index_head_dim**0.5)
            scores = scores.masked_fill(~visible[None], torch.finfo(scores.dtype).min)

            # Hierarchical candidate pool only for decoder reindex after candidate_source
            if (
                self.mode == "reindex"
                and self.layer_id > cfg.candidate_source_layer_id
                and "candidate_pool" in cache
            ):
                pool = cache["candidate_pool"]  # [B,T,C]
                # mask scores outside pool
                mask = torch.zeros_like(scores, dtype=torch.bool)
                for bi in range(b):
                    for ti in range(t):
                        valid = pool[bi, ti]
                        valid = valid[valid >= 0]
                        mask[bi, ti, valid] = True
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

            topk = min(cfg.index_topk, tc)
            topk_idx = torch.topk(scores, topk, dim=-1).indices
            cache = dict(cache)
            cache["topk_idx"] = topk_idx
            # candidate pool built at candidate_source_layer_id (decoder Full)
            if self.layer_id == cfg.candidate_source_layer_id:
                cache["candidate_pool"] = self._build_pool(scores)
            trace["index_action"] = "fresh_topk"
        else:
            topk_idx = cache["topk_idx"]
            topk = topk_idx.size(-1)
            trace["index_action"] = "reuse_topk"

        idx = topk_idx.unsqueeze(1).expand(b, self.n_heads, t, topk)
        idx_e = idx.unsqueeze(-1).expand(-1, -1, -1, -1, self.head_dim)
        sparse_k = torch.gather(main_k.unsqueeze(2).expand(-1, -1, t, -1, -1), 3, idx_e)
        sparse_v = torch.gather(main_v.unsqueeze(2).expand(-1, -1, t, -1, -1), 3, idx_e)
        sparse_scores = (q.unsqueeze(3) * sparse_k).sum(-1) * self.scale
        sparse_out = (F.softmax(sparse_scores, dim=-1).unsqueeze(-1) * sparse_v).sum(dim=3)

        fused = self._merge_heads(swa_out + sparse_out)
        out = self.o_b(self.o_a(fused))
        trace["main_kv_len"] = tc
        return out, cache, trace

    def _build_pool(self, scores: torch.Tensor) -> torch.Tensor:
        """Hierarchical Sparse Indexer：按 block 粗选再留位置。scores [B,T,S]."""
        cfg = self.cfg
        b, t, s = scores.shape
        bs = cfg.candidate_block_size
        n_blocks = (s + bs - 1) // bs
        block_score = []
        for i in range(n_blocks):
            block_score.append(scores[:, :, i * bs : min((i + 1) * bs, s)].max(dim=-1).values)
        block_score_t = torch.stack(block_score, dim=-1)
        top_b = min(cfg.candidate_topk_blocks, n_blocks)
        top_blocks = torch.topk(block_score_t, top_b, dim=-1).indices
        # 每 block 留全部 bs 个位置（报告 cap=8 且 block_size=8）
        max_c = top_b * bs
        pools = scores.new_full((b, t, max_c), -1, dtype=torch.long)
        for bi in range(b):
            for ti in range(t):
                cand = []
                for blk in top_blocks[bi, ti].tolist():
                    start = blk * bs
                    end = min(start + bs, s)
                    cand.extend(range(start, end))
                pools[bi, ti, : len(cand)] = torch.tensor(cand, device=scores.device, dtype=torch.long)
        return pools
