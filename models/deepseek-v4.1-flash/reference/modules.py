"""共享子模块：Norm / RoPE / mHC / MoE / Engram / Vision。"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DeepseekV41FlashConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-20) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0, max_pos: int = 1_048_576) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_pos = max_pos

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    cos = cos[None, None, :, : x.size(-1)]
    sin = sin[None, None, :, : x.size(-1)]
    return x * cos + rotate_half(x) * sin


def sinkhorn(mat: torch.Tensor, iters: int, eps: float) -> torch.Tensor:
    """行/列正数归一，近似双随机（教学用，非完整 Sinkhorn-Knopp 生产实现）。"""
    x = mat.clamp_min(eps).abs()
    for _ in range(iters):
        x = x / x.sum(dim=-1, keepdim=True).clamp_min(eps)
        x = x / x.sum(dim=-2, keepdim=True).clamp_min(eps)
    return x


class MHC(nn.Module):
    """hc_mult 路 residual + Single-Pass 风格：本层用上一层系数，并预测下一层系数。"""

    def __init__(self, cfg: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.n = cfg.hc_mult
        self.d = cfg.hidden_size
        self.iters = cfg.hc_sinkhorn_iters
        self.eps = cfg.hc_eps
        self.pred = nn.Linear(cfg.hidden_size, 3 * self.n * self.n, bias=False)
        self.pre_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def expand(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(2).expand(-1, -1, self.n, -1).contiguous()

    def collapse(self, streams: torch.Tensor) -> torch.Tensor:
        return streams.mean(dim=2)

    def init_coeffs(self, batch: int, seq: int, device: torch.device, dtype: torch.dtype):
        eye = torch.eye(self.n, device=device, dtype=dtype)
        eye = eye.view(1, 1, self.n, self.n).expand(batch, seq, self.n, self.n)
        return eye, eye, eye

    def predict(self, collapsed: torch.Tensor):
        b, t, _ = collapsed.shape
        raw = self.pred(collapsed).view(b, t, 3, self.n, self.n)
        a = sinkhorn(raw[:, :, 0], self.iters, self.eps)
        bb = sinkhorn(raw[:, :, 1], self.iters, self.eps)
        c = sinkhorn(raw[:, :, 2], self.iters, self.eps)
        return a, bb, c

    def mix(
        self,
        streams: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        branch: torch.Tensor,
    ) -> torch.Tensor:
        # streams/branch: [B,T,n,d]
        mixed_in = torch.einsum("btij,btjd->btid", a, streams)
        mixed_in = self.pre_norm(mixed_in)
        branch_n = self.expand(branch) if branch.dim() == 3 else branch
        out = torch.einsum("btij,btjd->btid", b, streams) + torch.einsum(
            "btij,btjd->btid", c, branch_n
        )
        return out


class SwiGLUExpert(nn.Module):
    def __init__(self, cfg: DeepseekV41FlashConfig) -> None:
        super().__init__()
        h, m = cfg.hidden_size, cfg.moe_intermediate_size
        self.w1 = nn.Linear(h, m, bias=False)
        self.w2 = nn.Linear(h, m, bias=False)
        self.w3 = nn.Linear(m, h, bias=False)
        self.limit = cfg.swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.w1(x).clamp(-self.limit, self.limit)
        b = self.w2(x).clamp(-self.limit, self.limit)
        return self.w3(F.silu(a) * b)


class DeepseekV41MoE(nn.Module):
    def __init__(self, cfg: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.gate = nn.Linear(cfg.hidden_size, cfg.n_routed_experts, bias=False)
        self.shared = nn.ModuleList([SwiGLUExpert(cfg) for _ in range(cfg.n_shared_experts)])
        self.experts = nn.ModuleList([SwiGLUExpert(cfg) for _ in range(cfg.n_routed_experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.gate(x)
        # sqrtsoftplus scoring（结构对齐名字；实现用 softplus+sqrt）
        scores = torch.sqrt(F.softplus(logits) + 1e-9)
        vals, idxs = torch.topk(scores, self.cfg.num_experts_per_tok, dim=-1)
        if self.cfg.norm_topk_prob:
            vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        vals = vals * self.cfg.routed_scaling_factor

        out = torch.zeros_like(x)
        for expert in self.shared:
            out = out + expert(x)

        b, t, k = idxs.shape
        flat = x.reshape(b * t, -1)
        for slot in range(k):
            expert_ids = idxs[:, :, slot].reshape(-1)
            w = vals[:, :, slot].reshape(-1, 1)
            for eid, expert in enumerate(self.experts):
                mask = expert_ids == eid
                if not bool(mask.any()):
                    continue
                y = expert(flat[mask])
                buf = flat.new_zeros(flat.shape)
                buf[mask] = y * w[mask]
                out = out + buf.view_as(x)
        return out


class Engram(nn.Module):
    def __init__(self, cfg: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.cfg = cfg
        orders = list(range(2, cfg.engram_max_ngram_size + 1))
        self.orders = orders
        self.tables = nn.ModuleDict()
        for order in orders:
            self.tables[str(order)] = nn.ModuleList(
                [
                    nn.Embedding(cfg.engram_table_size, cfg.engram_head_dim)
                    for _ in range(cfg.engram_n_heads)
                ]
            )
        total = cfg.engram_head_dim * cfg.engram_n_heads * len(orders)
        self.value = nn.Linear(total, cfg.hidden_size, bias=False)
        self.gate = nn.Linear(cfg.hidden_size + total, cfg.hidden_size, bias=True)

    def _hash(self, ids: torch.Tensor, order: int, head: int) -> torch.Tensor:
        b, t = ids.shape
        acc = torch.ones(b, t, dtype=torch.long, device=ids.device)
        prime = 16777619 + head * 97
        for k in range(order):
            shifted = F.pad(ids, (order - 1, 0), value=self.cfg.engram_pad_token_id)[:, k : k + t]
            acc = (acc * prime + shifted) % self.cfg.engram_table_size
        return acc

    def forward(self, token_ids: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        chunks: List[torch.Tensor] = []
        for order in self.orders:
            head_embs = []
            for h, table in enumerate(self.tables[str(order)]):
                head_embs.append(table(self._hash(token_ids, order, h)))
            chunks.append(torch.cat(head_embs, dim=-1))
        mem = torch.cat(chunks, dim=-1)
        g = torch.sigmoid(self.gate(torch.cat([hidden, mem], dim=-1)))
        return hidden + g * self.value(mem)


class VisionEncoder(nn.Module):
    def __init__(self, cfg: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.vision_hidden_size
        self.patch = nn.Conv2d(
            3,
            d,
            kernel_size=cfg.vision_patch_size,
            stride=cfg.vision_patch_size,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.vision_num_attention_heads,
            dim_feedforward=cfg.vision_intermediate_size,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.vision_num_hidden_layers)
        r = cfg.vision_downsample_ratio
        self.unshuffle = r
        self.projector = nn.Sequential(
            nn.Linear(d * r * r, cfg.hidden_size),
            nn.GELU(),
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
        )

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        x = self.patch(pixels)
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        tokens = self.encoder(tokens)
        # reshape back for unshuffle
        x = tokens.transpose(1, 2).view(b, c, h, w)
        r = self.unshuffle
        assert h % r == 0 and w % r == 0
        x = x.view(b, c, h // r, r, w // r, r)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        x = x.view(b, c * r * r, h // r, w // r)
        x = x.flatten(2).transpose(1, 2)
        return self.projector(x)
