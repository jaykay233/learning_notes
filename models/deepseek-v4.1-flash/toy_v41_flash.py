"""
DeepSeek-V4.1-Flash 教学用精简 PyTorch 版（CPU 可跑）。

真实模型（Tech Report §4.2.1）约：
  40 层 = 20 encoder + 20 decoder, d=5120, MoE 384 routed / top-6,
  CSA2 Full/Reindex/Reuse + SWA, CED, Single-Pass mHC, Engram, DSpark...

本文件只保留“挖透结构”所需的四条主干：
  1. CED：decoder 的 global KV 从 encoder 末层 hidden 投影
  2. CSA2：Full / Reindex / Reuse 三模式 + 非重叠压缩
  3. SWA：每层本地窗口 KV（与 global 稀疏分支并列）
  4. MoE + 简化 mHC（hc_mult 路 residual mixing）

刻意省略：视觉塔、Engram、DSpark、FP4 KV、Hierarchical Sparse Indexer、
真实 MLA LoRA 形状、Single-Pass Sinkhorn 训练细节。维度也缩到玩具级。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

Csa2Mode = Literal["full", "reindex", "reuse", "swa_only"]


@dataclass
class ToyConfig:
    vocab_size: int = 128
    d_model: int = 64
    n_heads: int = 4
    head_dim: int = 16
    n_encoder_layers: int = 4
    n_decoder_layers: int = 4
    window_size: int = 8
    # encoder CSA2 压缩比 m=2；decoder m=1（与报告一致的相对关系）
    encoder_compress: int = 2
    decoder_compress: int = 1
    sparse_topk: int = 4
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    moe_topk: int = 2
    moe_intermediate: int = 32
    hc_mult: int = 4
    max_seq_len: int = 64
    # 与报告同构的缩小版层表：
    # enc: SWA, SWA, Full(m=2), Reuse
    # dec: Full(m=1), Reuse, Reindex, Reuse
    layer_modes: Tuple[Csa2Mode, ...] = (
        "swa_only",
        "swa_only",
        "full",
        "reuse",
        "full",
        "reuse",
        "reindex",
        "reuse",
    )

    @property
    def n_layers(self) -> int:
        return self.n_encoder_layers + self.n_decoder_layers

    @property
    def encoder_boundary(self) -> int:
        return self.n_encoder_layers


def causal_mask(t: int, device: torch.device) -> torch.Tensor:
    return torch.tril(torch.ones(t, t, device=device, dtype=torch.bool))


def sliding_window_mask(t: int, window: int, device: torch.device) -> torch.Tensor:
    full = causal_mask(t, device)
    idx = torch.arange(t, device=device)
    band = (idx[None, :] > idx[:, None] - window) & (idx[None, :] <= idx[:, None])
    return full & band


def nonoverlap_compress(x: torch.Tensor, ratio: int) -> torch.Tensor:
    """把序列维按 ratio 非重叠折叠；末尾不足一块则丢弃（教学简化）。

    x: [B, T, ...] -> [B, T//ratio, ...]
    """
    if ratio <= 1:
        return x
    t = x.size(1)
    keep = (t // ratio) * ratio
    if keep == 0:
        raise ValueError(f"seq_len={t} shorter than compress ratio={ratio}")
    x = x[:, :keep]
    shape = (x.size(0), keep // ratio, ratio) + x.shape[2:]
    return x.view(shape).mean(dim=2)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return self.weight * (x / rms)


class MHCMixer(nn.Module):
    """简化 mHC：把 hc_mult 路 residual 做一次线性混合。

    真实模型还有 Sinkhorn 约束与 Single-Pass 融合；这里只保留“多路流 + 混合”
    这个心智模型，方便对照真实 mHC 笔记。
    """

    def __init__(self, d_model: int, hc_mult: int) -> None:
        super().__init__()
        self.hc_mult = hc_mult
        self.mix = nn.Linear(hc_mult * d_model, hc_mult * d_model, bias=False)

    def expand(self, x: torch.Tensor) -> torch.Tensor:
        # [B, T, D] -> [B, T, H, D]
        return x.unsqueeze(2).expand(-1, -1, self.hc_mult, -1).contiguous()

    def forward_mix(self, streams: torch.Tensor) -> torch.Tensor:
        b, t, h, d = streams.shape
        flat = streams.reshape(b, t, h * d)
        mixed = self.mix(flat).view(b, t, h, d)
        return mixed

    def collapse(self, streams: torch.Tensor) -> torch.Tensor:
        return streams.mean(dim=2)


class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, intermediate: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, intermediate, bias=False)
        self.w2 = nn.Linear(d_model, intermediate, bias=False)
        self.w3 = nn.Linear(intermediate, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class ToyMoE(nn.Module):
    def __init__(self, cfg: ToyConfig) -> None:
        super().__init__()
        self.topk = cfg.moe_topk
        self.gate = nn.Linear(cfg.d_model, cfg.n_routed_experts, bias=False)
        self.routed = nn.ModuleList(
            [SwiGLUExpert(cfg.d_model, cfg.moe_intermediate) for _ in range(cfg.n_routed_experts)]
        )
        self.shared = nn.ModuleList(
            [SwiGLUExpert(cfg.d_model, cfg.moe_intermediate) for _ in range(cfg.n_shared_experts)]
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # x: [B, T, D]
        logits = self.gate(x)
        values, indices = torch.topk(logits, self.topk, dim=-1)
        weights = F.softmax(values, dim=-1)

        out = torch.zeros_like(x)
        for expert in self.shared:
            out = out + expert(x)

        b, t, k = indices.shape
        flat_x = x.reshape(b * t, -1)
        for slot in range(k):
            expert_ids = indices[:, :, slot].reshape(-1)
            slot_w = weights[:, :, slot].reshape(-1, 1)
            for eid, expert in enumerate(self.routed):
                mask = expert_ids == eid
                if not mask.any():
                    continue
                y = expert(flat_x[mask])
                contrib = torch.zeros_like(flat_x)
                contrib[mask] = y * slot_w[mask]
                out = out + contrib.view_as(x)

        return out, {"expert_indices": indices, "expert_weights": weights}


class CSA2Attention(nn.Module):
    """一层 CSA2(+SWA) 的玩具实现。"""

    def __init__(self, cfg: ToyConfig, mode: Csa2Mode, compress_ratio: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.mode = mode
        self.compress_ratio = compress_ratio
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        assert d == cfg.n_heads * cfg.head_dim

        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(d, 2 * d, bias=False)  # SWA / Full 本地 KV
        self.o_proj = nn.Linear(d, d, bias=False)

        # Full 模式：从 hidden 产生 global main KV；decoder Full 则从 encoder 末层 hidden 产生
        self.global_kv_proj = nn.Linear(d, 2 * d, bias=False)
        # indexer：用 main K 投影出 indexer K，用本层 Q 打分选 Top-K
        self.indexer_k_proj = nn.Linear(d, cfg.head_dim, bias=False)
        self.indexer_q_proj = nn.Linear(d, cfg.head_dim, bias=False)

        self.scale = cfg.head_dim**-0.5

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, h, t, d = x.shape
        return x.transpose(1, 2).contiguous().view(b, t, h * d)

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # q/k/v: [B, H, Tq, D] / [B, H, Tk, D]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        probs = F.softmax(scores, dim=-1)
        return torch.matmul(probs, v)

    def forward(
        self,
        x: torch.Tensor,
        *,
        shared_hidden_for_global: Optional[torch.Tensor],
        cache: Dict[str, torch.Tensor],
        produce_global: bool,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, object]]:
        """
        shared_hidden_for_global:
          encoder Full: 用本层 x
          decoder Full: 用 encoder 末层 hidden（CED）
        cache: 跨层共享的 main_k/main_v/indexer_k/topk_idx
        """
        cfg = self.cfg
        b, t, _ = x.shape
        device = x.device
        trace: Dict[str, object] = {"mode": self.mode, "compress_ratio": self.compress_ratio}

        q = self._split_heads(self.q_proj(x))
        kv = self.kv_proj(x)
        k_local, v_local = kv.chunk(2, dim=-1)
        k_local = self._split_heads(k_local)
        v_local = self._split_heads(v_local)

        # --- SWA 分支（除概念上“只走窗口”的层外，CSA2 层也保留）---
        swa_mask = sliding_window_mask(t, cfg.window_size, device)[None, None]
        swa_out = self._attend(q, k_local, v_local, swa_mask)

        if self.mode == "swa_only":
            out = self.o_proj(self._merge_heads(swa_out))
            trace["branches"] = ["swa"]
            return out, cache, trace

        # --- Global / CSA2 分支 ---
        if self.mode == "full":
            assert produce_global
            src = shared_hidden_for_global if shared_hidden_for_global is not None else x
            gkv = self.global_kv_proj(src)
            gk, gv = gkv.chunk(2, dim=-1)
            gk = nonoverlap_compress(gk, self.compress_ratio)  # [B, Tc, D]
            gv = nonoverlap_compress(gv, self.compress_ratio)
            # indexer K 从 main K 投影（报告：CSA2 用 main KV 投影 indexer K）
            indexer_k = self.indexer_k_proj(gk)  # [B, Tc, Di]
            main_k = self._split_heads(gk)
            main_v = self._split_heads(gv)
            cache = {
                "main_k": main_k,
                "main_v": main_v,
                "indexer_k": indexer_k,
            }
            trace["global_source"] = "computed"
        else:
            # reindex / reuse：复用最近 Full 的 main KV + indexer K
            main_k = cache["main_k"]
            main_v = cache["main_v"]
            indexer_k = cache["indexer_k"]
            trace["global_source"] = "reused_cache"

        tc = main_k.size(2)
        # 压缩后的因果可见：query t 只能看 floor(t/ratio) 及之前的压缩槽
        # decoder m=1 时 ratio=1，槽位与 token 对齐。
        ratio = max(self.compress_ratio, 1)
        q_pos = torch.arange(t, device=device)
        k_pos = torch.arange(tc, device=device)
        visible = (k_pos[None, :] <= (q_pos[:, None] // ratio))  # [T, Tc]

        if self.mode in ("full", "reindex"):
            iq = self.indexer_q_proj(self._merge_heads(q))  # [B, T, Di]
            # iq: [B, T, Di], indexer_k: [B, Tc, Di]
            index_scores = torch.einsum("btd,bcd->btc", iq, indexer_k)
            index_scores = index_scores.masked_fill(~visible[None], torch.finfo(index_scores.dtype).min)
            topk = min(cfg.sparse_topk, tc)
            topk_idx = torch.topk(index_scores, topk, dim=-1).indices  # [B, T, K]
            cache = dict(cache)
            cache["topk_idx"] = topk_idx
            trace["index_action"] = "fresh_topk"
        else:
            topk_idx = cache["topk_idx"]
            topk = topk_idx.size(-1)
            trace["index_action"] = "reuse_topk"

        # main_k/v: [B, H, Tc, D] -> 按每个 query 的 top-k 槽 gather 成 [B, H, T, K, D]
        idx = topk_idx.unsqueeze(1).expand(b, cfg.n_heads, t, topk)  # [B, H, T, K]
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, -1, cfg.head_dim)
        main_k_exp = main_k.unsqueeze(2).expand(-1, -1, t, -1, -1)
        main_v_exp = main_v.unsqueeze(2).expand(-1, -1, t, -1, -1)
        sparse_k = torch.gather(main_k_exp, 3, idx_exp)
        sparse_v = torch.gather(main_v_exp, 3, idx_exp)
        # 对稀疏槽做一次小 attention（因果已在 indexer 选槽时保证）
        sparse_scores = (q.unsqueeze(3) * sparse_k).sum(-1) * self.scale  # [B,H,T,K]
        sparse_probs = F.softmax(sparse_scores, dim=-1)
        sparse_out = (sparse_probs.unsqueeze(-1) * sparse_v).sum(dim=3)  # [B,H,T,D]

        fused = swa_out + sparse_out
        out = self.o_proj(self._merge_heads(fused))
        trace["branches"] = ["swa", "sparse_global"]
        trace["topk_idx_shape"] = tuple(topk_idx.shape)
        trace["main_kv_len"] = tc
        return out, cache, trace


class ToyBlock(nn.Module):
    def __init__(self, cfg: ToyConfig, layer_id: int, mode: Csa2Mode) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.mode = mode
        self.is_decoder = layer_id >= cfg.encoder_boundary
        compress = cfg.decoder_compress if self.is_decoder else cfg.encoder_compress
        if mode == "swa_only":
            compress = 1
        self.attn = CSA2Attention(cfg, mode, compress)
        self.moe = ToyMoE(cfg)
        self.n1 = RMSNorm(cfg.d_model)
        self.n2 = RMSNorm(cfg.d_model)
        self.mhc_pre = MHCMixer(cfg.d_model, cfg.hc_mult)
        self.mhc_mid = MHCMixer(cfg.d_model, cfg.hc_mult)
        self.mhc_post = MHCMixer(cfg.d_model, cfg.hc_mult)

    def forward(
        self,
        x: torch.Tensor,
        *,
        streams: torch.Tensor,
        encoder_final: Optional[torch.Tensor],
        shared_cache: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Dict[str, object]]:
        # streams: [B, T, H, D]
        mixed = self.mhc_pre.forward_mix(streams)
        attn_in = self.n1(self.mhc_pre.collapse(mixed))

        produce_global = self.mode == "full"
        if self.is_decoder and produce_global:
            shared_hidden = encoder_final
        else:
            shared_hidden = attn_in

        attn_out, shared_cache, attn_trace = self.attn(
            attn_in,
            shared_hidden_for_global=shared_hidden,
            cache=shared_cache,
            produce_global=produce_global,
        )

        streams = mixed + self.mhc_mid.expand(attn_out)
        streams = self.mhc_mid.forward_mix(streams)
        moe_in = self.n2(self.mhc_mid.collapse(streams))
        moe_out, moe_trace = self.moe(moe_in)
        streams = streams + self.mhc_post.expand(moe_out)
        streams = self.mhc_post.forward_mix(streams)
        x_out = self.mhc_post.collapse(streams)

        trace = {
            "layer_id": self.layer_id,
            "is_decoder": self.is_decoder,
            **attn_trace,
            "moe_topk": moe_trace["expert_indices"][0, 0].tolist(),
        }
        return x_out, streams, shared_cache, trace


class ToyDeepSeekV41Flash(nn.Module):
    def __init__(self, cfg: ToyConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ToyConfig()
        assert len(self.cfg.layer_modes) == self.cfg.n_layers
        self.embed = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                ToyBlock(self.cfg, i, mode)
                for i, mode in enumerate(self.cfg.layer_modes)
            ]
        )
        self.final_norm = RMSNorm(self.cfg.d_model)
        self.lm_head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)
        self.mhc_in = MHCMixer(self.cfg.d_model, self.cfg.hc_mult)

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, List[Dict[str, object]]]:
        cfg = self.cfg
        x = self.embed(input_ids)
        streams = self.mhc_in.expand(x)
        shared_cache: Dict[str, torch.Tensor] = {}
        encoder_final: Optional[torch.Tensor] = None
        traces: List[Dict[str, object]] = []

        for layer in self.blocks:
            x, streams, shared_cache, trace = layer(
                x,
                streams=streams,
                encoder_final=encoder_final,
                shared_cache=shared_cache,
            )
            traces.append(trace)
            if layer.layer_id == cfg.encoder_boundary - 1:
                encoder_final = x
                # CED：进入 decoder 前清空“本段 Full 缓存”语义上由 decoder Full 重新从 encoder_final 投影
                shared_cache = {}

        logits = self.lm_head(self.final_norm(x))
        return logits, traces


def run_self_check() -> None:
    torch.manual_seed(0)
    cfg = ToyConfig()
    model = ToyDeepSeekV41Flash(cfg)
    model.eval()

    # T=16：encoder m=2 时压缩槽=8，sparse_topk=4 合法
    ids = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        logits, traces = model(ids)

    assert logits.shape == (1, 16, cfg.vocab_size)
    assert len(traces) == cfg.n_layers

    modes = [t["mode"] for t in traces]
    assert modes == list(cfg.layer_modes), modes

    # encoder Full (layer 2) 应写出 cache；Reuse (3) 应 reuse_topk
    assert traces[2]["index_action"] == "fresh_topk"
    assert traces[2]["global_source"] == "computed"
    assert traces[2]["main_kv_len"] == 16 // cfg.encoder_compress
    assert traces[3]["index_action"] == "reuse_topk"
    assert traces[3]["global_source"] == "reused_cache"

    # decoder Full (layer 4) 重新计算 global（来自 encoder_final）
    assert traces[4]["mode"] == "full"
    assert traces[4]["global_source"] == "computed"
    assert traces[4]["main_kv_len"] == 16 // cfg.decoder_compress
    assert traces[5]["index_action"] == "reuse_topk"
    assert traces[6]["index_action"] == "fresh_topk"  # reindex
    assert traces[6]["global_source"] == "reused_cache"
    assert traces[7]["index_action"] == "reuse_topk"

    # 参数量级：玩具级，方便 CPU 秒级跑完
    n_params = sum(p.numel() for p in model.parameters())
    print("logits.shape     =", tuple(logits.shape))
    print("n_params         =", n_params)
    print("layer modes      =", modes)
    for t in traces:
        print(
            f"L{t['layer_id']}: mode={t['mode']:<8} "
            f"dec={t['is_decoder']} "
            f"src={t.get('global_source', '-'):<14} "
            f"idx={t.get('index_action', '-'):<11} "
            f"kv_len={t.get('main_kv_len', '-')}"
        )
    print("self-check OK")


if __name__ == "__main__":
    run_self_check()
