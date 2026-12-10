"""
DeepSeek-V4.1-Flash 玩具扩展：视觉 / Engram / DSpark / FP4 KV / 层级 Indexer。

与 toy_v41_flash.py 配套。每个模块都是可独立跑通的缩小实现，
对应 Tech Report 的机制，不追求数值对齐生产权重。

运行：
  python3 models/deepseek-v4.1-flash/toy_extensions.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1) Vision：patch → pixel-unshuffle → MLP → 插入 image token 位
# ---------------------------------------------------------------------------


class ToyVisionTower(nn.Module):
    """报告：ViT(32L, d=1024, heads=16, patch=14) + 3×3 unshuffle + 2-layer MLP。

    玩具：小卷积当 patch embed，再做 2×2 unshuffle 与两层投影。
    """

    def __init__(self, d_model: int = 64, patch: int = 4, unshuffle: int = 2) -> None:
        super().__init__()
        self.patch = patch
        self.unshuffle = unshuffle
        self.patch_embed = nn.Conv2d(3, 32, kernel_size=patch, stride=patch)
        # unshuffle 把 (H,W) 收成 (H/r, W/r)，通道 × r^2
        self.proj = nn.Sequential(
            nn.Linear(32 * unshuffle * unshuffle, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: [B, 3, H, W]，H/W 能被 patch*unshuffle 整除
        x = self.patch_embed(images)  # [B, 32, h, w]
        b, c, h, w = x.shape
        r = self.unshuffle
        assert h % r == 0 and w % r == 0
        x = x.view(b, c, h // r, r, w // r, r)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        x = x.view(b, c * r * r, h // r, w // r)
        x = x.flatten(2).transpose(1, 2)  # [B, N, C*r*r]
        return self.proj(x)  # [B, N, d_model]


def insert_vision_tokens(
    text_embeds: torch.Tensor,
    vision_embeds: torch.Tensor,
    image_positions: Sequence[int],
) -> torch.Tensor:
    """把视觉 token 写进文本 embedding 序列的占位位置。"""
    out = text_embeds.clone()
    assert len(image_positions) == vision_embeds.size(1)
    for i, pos in enumerate(image_positions):
        out[:, pos, :] = vision_embeds[:, i, :]
    return out


def demo_vision() -> None:
    tower = ToyVisionTower(d_model=64, patch=4, unshuffle=2)
    images = torch.randn(1, 3, 16, 16)
    vision = tower(images)
    # 16/4=4 → unshuffle2 → 2×2 = 4 visual tokens
    assert vision.shape == (1, 4, 64), vision.shape
    text = torch.randn(1, 10, 64)
    fused = insert_vision_tokens(text, vision, image_positions=[2, 3, 4, 5])
    assert torch.allclose(fused[:, 2:6], vision)
    print("vision OK:", tuple(vision.shape), "inserted at", [2, 3, 4, 5])


# ---------------------------------------------------------------------------
# 2) Engram：N-gram hash 查表 + gate 注入
# ---------------------------------------------------------------------------


def ngram_hashes(token_ids: torch.Tensor, order: int, n_heads: int, table_size: int) -> torch.Tensor:
    """确定性多头 hash。token_ids: [B, T] → [B, T, n_heads]（位置 t 用 t-order+1..t）。"""
    b, t = token_ids.shape
    device = token_ids.device
    out = torch.zeros(b, t, n_heads, dtype=torch.long, device=device)
    primes = torch.tensor([16777619, 2166136261 % 10007 + 97, 1315423911 % 10007 + 13], device=device)
    for head in range(n_heads):
        acc = torch.ones(b, t, dtype=torch.long, device=device)
        for k in range(order):
            shifted = F.pad(token_ids, (order - 1, 0), value=0)[:, k : k + t]
            acc = (acc * int(primes[head % len(primes)]) + shifted) % table_size
        out[:, :, head] = acc
    return out


class ToyEngram(nn.Module):
    """报告：orders={2,3,4}，8 hash heads，每 order 总维 2048，表约 16M/head。

    玩具：orders={2,3}，2 heads，表 64，emb_dim=16，gate 注入 hidden。
    """

    def __init__(
        self,
        d_model: int = 64,
        orders: Tuple[int, ...] = (2, 3),
        n_heads: int = 2,
        table_size: int = 64,
        emb_dim: int = 16,
    ) -> None:
        super().__init__()
        self.orders = orders
        self.n_heads = n_heads
        self.table_size = table_size
        self.tables = nn.ModuleDict(
            {
                str(order): nn.ModuleList(
                    [nn.Embedding(table_size, emb_dim) for _ in range(n_heads)]
                )
                for order in orders
            }
        )
        total = emb_dim * n_heads * len(orders)
        self.key = nn.Linear(d_model, total, bias=False)
        self.value = nn.Linear(total, d_model, bias=False)
        self.gate = nn.Linear(d_model + total, d_model)

    def forward(self, token_ids: torch.Tensor, hidden: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        chunks: List[torch.Tensor] = []
        hash_trace: Dict[str, torch.Tensor] = {}
        for order in self.orders:
            idxs = ngram_hashes(token_ids, order, self.n_heads, self.table_size)
            hash_trace[f"order{order}"] = idxs
            head_embs = []
            for h, table in enumerate(self.tables[str(order)]):
                head_embs.append(table(idxs[:, :, h]))
            chunks.append(torch.cat(head_embs, dim=-1))
        mem = torch.cat(chunks, dim=-1)  # [B, T, total]
        # context-aware gate：hidden 与 mem 共同决定写入强度
        g = torch.sigmoid(self.gate(torch.cat([hidden, mem], dim=-1)))
        injected = hidden + g * self.value(mem)
        return injected, {"hashes": hash_trace, "gate_mean": g.mean().detach()}


def demo_engram() -> None:
    eng = ToyEngram()
    ids = torch.randint(0, 50, (1, 8))
    h = torch.randn(1, 8, 64)
    out, tr = eng(ids, h)
    assert out.shape == h.shape
    assert tr["hashes"]["order2"].shape == (1, 8, 2)
    print("engram OK: gate_mean=", float(tr["gate_mean"]), "hash_o2=", tuple(tr["hashes"]["order2"].shape))


# ---------------------------------------------------------------------------
# 3) DSpark：半自回归 draft + 置信度调度验证长度
# ---------------------------------------------------------------------------


@dataclass
class DSparkSchedule:
    draft_tokens: List[int]
    accept_probs: List[float]
    chosen_verify_len: int
    prefix_survival: List[float]


class ToyDSpark(nn.Module):
    """报告：3 个 SWA block，一次前向出 5 个 draft 位；Markov + confidence head。

    玩具：单层 SWA-ish 线性，并行出 draft_len 个位置的 logits；confidence 估存活概率，
    再按吞吐曲线选验证长度。
    """

    def __init__(self, d_model: int = 64, vocab: int = 128, draft_len: int = 5, window: int = 8) -> None:
        super().__init__()
        self.draft_len = draft_len
        self.window = window
        self.embed = nn.Embedding(vocab, d_model)
        self.block = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, batch_first=True, norm_first=True
        )
        self.base_head = nn.Linear(d_model, vocab)
        self.markov = nn.Linear(d_model, vocab)  # 简化：位置依赖仍由 hidden 携带
        self.confidence = nn.Linear(d_model, 1)

    def draft(self, prefix_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # prefix_ids: [B, T] → 在末尾并行预测 draft_len 个位置
        b, t = prefix_ids.shape
        # 用重复末 token 占位形成 T+draft_len 的输入（半自回归教学简化）
        pad = prefix_ids[:, -1:].expand(b, self.draft_len)
        ids = torch.cat([prefix_ids, pad], dim=1)
        x = self.embed(ids)
        # 因果 + 窗口 mask
        l = ids.size(1)
        mask = torch.triu(torch.ones(l, l, dtype=torch.bool), diagonal=1)
        # TransformerEncoderLayer 的 mask True=屏蔽
        h = self.block(x, src_mask=mask)
        draft_h = h[:, t : t + self.draft_len]
        logits = self.base_head(draft_h) + 0.1 * self.markov(draft_h)
        conf = torch.sigmoid(self.confidence(draft_h)).squeeze(-1)  # [B, draft_len]
        tokens = logits.argmax(dim=-1)
        return tokens, conf, logits

    def schedule_verify_len(
        self,
        conf: torch.Tensor,
        throughput_by_len: Sequence[float],
    ) -> DSparkSchedule:
        """prefix survival S_k = Π_{i<=k} conf_i；选 argmax_k S_k * throughput[k]。"""
        conf_list = conf[0].tolist()
        survival = []
        s = 1.0
        for c in conf_list:
            s *= c
            survival.append(s)
        scores = [survival[k] * throughput_by_len[k] for k in range(len(survival))]
        best = int(max(range(len(scores)), key=lambda i: scores[i])) + 1
        return DSparkSchedule(
            draft_tokens=[],
            accept_probs=conf_list,
            chosen_verify_len=best,
            prefix_survival=survival,
        )


def demo_dspark() -> None:
    ds = ToyDSpark()
    prefix = torch.randint(0, 128, (1, 6))
    tokens, conf, logits = ds.draft(prefix)
    assert tokens.shape == (1, 5) and conf.shape == (1, 5) and logits.shape == (1, 5, 128)
    # 假吞吐：验证越长单次越亏，曲线先升后降
    thr = [1.0, 1.4, 1.6, 1.3, 1.0]
    conf_fixed = torch.tensor([[0.9, 0.85, 0.5, 0.4, 0.3]])
    # 手动算 schedule
    survival = []
    s = 1.0
    for c in conf_fixed[0].tolist():
        s *= c
        survival.append(s)
    scores = [survival[k] * thr[k] for k in range(5)]
    best = int(max(range(5), key=lambda i: scores[i])) + 1
    sched = DSparkSchedule(tokens[0].tolist(), conf_fixed[0].tolist(), best, survival)
    assert sched.chosen_verify_len == best
    print(
        "dspark OK: draft=",
        tokens[0].tolist(),
        "verify_len=",
        sched.chosen_verify_len,
        "survival=",
        [round(x, 3) for x in survival],
    )


# ---------------------------------------------------------------------------
# 4) FP4 KV：全局 KV 伪 4bit 存 + 反量化使用
# ---------------------------------------------------------------------------


def fake_fp4_quantize(x: torch.Tensor, group: int = 8) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """按最后一维分组：存 int4 码（用 int8 容器）+ 组 scale。

    真实 FP4 有特定指数/尾数布局；这里只保留“低比特存储 + scale 恢复”契约。
    返回 (q, scale, pad)：q 形状 [..., n_groups, group]，scale 形状 [..., n_groups]。
    """
    last = x.size(-1)
    pad = (group - last % group) % group
    if pad:
        x = F.pad(x, (0, pad))
    n_groups = x.size(-1) // group
    flat = x.reshape(*x.shape[:-1], n_groups, group)
    scale = flat.abs().amax(dim=-1).clamp_min(1e-8)
    q = torch.round((flat / scale.unsqueeze(-1)) * 7).clamp(-7, 7).to(torch.int8)
    return q, scale, pad


def fake_fp4_dequantize(q: torch.Tensor, scale: torch.Tensor, pad: int, orig_last: int) -> torch.Tensor:
    recon = (q.float() / 7.0) * scale.unsqueeze(-1)
    recon = recon.reshape(*q.shape[:-2], q.size(-2) * q.size(-1))
    if pad:
        recon = recon[..., :-pad]
    assert recon.size(-1) == orig_last
    return recon


def fp4_roundtrip(x: torch.Tensor, group: int = 8) -> Tuple[torch.Tensor, float]:
    q, scale, pad = fake_fp4_quantize(x, group=group)
    recon = fake_fp4_dequantize(q, scale, pad=pad, orig_last=x.size(-1))
    mse = F.mse_loss(recon, x).item()
    return recon, mse


def demo_fp4() -> None:
    kv = torch.randn(1, 4, 16, 32)  # [B, H, T, D]
    recon, mse = fp4_roundtrip(kv, group=8)
    assert recon.shape == kv.shape, (recon.shape, kv.shape)
    assert mse < 0.5, mse
    bytes_fp16 = kv.numel() * 2
    bytes_fp4 = kv.numel() // 2 + (kv.numel() // 8) * 2  # 粗算：4bit 本体 + scale(fp16)/8
    print("fp4 OK: mse=", round(mse, 4), "fp16_bytes~", bytes_fp16, "fp4_bytes~", bytes_fp4)


# ---------------------------------------------------------------------------
# 5) Hierarchical Sparse Indexer：Full 建候选池，Reindex 只在池内 top-k
# ---------------------------------------------------------------------------


def build_candidate_pool(
    index_scores: torch.Tensor,
    *,
    block_size: int,
    max_blocks: int,
    positions_per_block_cap: int,
) -> torch.Tensor:
    """index_scores: [T, S]（单 batch 教学）。

    1) 每 block 取 max score
    2) 选 top max_blocks 个 block
    3) 每个选中 block 保留至多 positions_per_block_cap 个最高分位置
    返回候选位置 ids: [T, C]（不足则 -1 pad）
    """
    t, s = index_scores.shape
    n_blocks = (s + block_size - 1) // block_size
    block_scores = []
    for b in range(n_blocks):
        seg = index_scores[:, b * block_size : min((b + 1) * block_size, s)]
        block_scores.append(seg.max(dim=-1).values)
    block_scores_t = torch.stack(block_scores, dim=-1)  # [T, n_blocks]
    top_blocks = torch.topk(block_scores_t, k=min(max_blocks, n_blocks), dim=-1).indices  # [T, B]

    pools = []
    max_c = max_blocks * positions_per_block_cap
    for qi in range(t):
        cand: List[int] = []
        for bid in top_blocks[qi].tolist():
            start = bid * block_size
            end = min(start + block_size, s)
            seg_scores = index_scores[qi, start:end]
            keep = min(positions_per_block_cap, end - start)
            local = torch.topk(seg_scores, keep).indices + start
            cand.extend(local.tolist())
        # pad
        if len(cand) < max_c:
            cand = cand + [-1] * (max_c - len(cand))
        pools.append(cand[:max_c])
    return torch.tensor(pools, dtype=torch.long)


def reindex_within_pool(
    index_scores: torch.Tensor,
    pool: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """在候选池内重新 top-k。pool 中 -1 为 pad。"""
    t, s = index_scores.shape
    out = []
    for qi in range(t):
        valid = [int(p) for p in pool[qi].tolist() if p >= 0]
        if not valid:
            out.append([0] * topk)
            continue
        scores = index_scores[qi, valid]
        k = min(topk, len(valid))
        pick = torch.topk(scores, k).indices.tolist()
        chosen = [valid[i] for i in pick]
        if len(chosen) < topk:
            chosen += [chosen[-1]] * (topk - len(chosen))
        out.append(chosen)
    return torch.tensor(out, dtype=torch.long)


def demo_hierarchical_indexer() -> None:
    torch.manual_seed(0)
    t, s = 4, 32
    # 因果可见：query i 只能看 <=i 的扩展位置；这里 S 当作压缩槽，简化为全可见打分
    scores = torch.randn(t, s)
    # Full 层：建池
    pool = build_candidate_pool(scores, block_size=4, max_blocks=3, positions_per_block_cap=2)
    assert pool.shape == (t, 6)
    # Reindex 层：只在池内选 top-2
    top = reindex_within_pool(scores, pool, topk=2)
    assert top.shape == (t, 2)
    for qi in range(t):
        valid_pool = set(int(x) for x in pool[qi].tolist() if x >= 0)
        for idx in top[qi].tolist():
            assert idx in valid_pool
    print("hierarchical indexer OK: pool=", tuple(pool.shape), "reindex_topk=", tuple(top.shape))
    print("  q0 pool=", [int(x) for x in pool[0].tolist() if x >= 0], "topk=", top[0].tolist())


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    demo_vision()
    demo_engram()
    demo_dspark()
    demo_fp4()
    demo_hierarchical_indexer()
    print("all extension self-checks OK")


if __name__ == "__main__":
    main()
