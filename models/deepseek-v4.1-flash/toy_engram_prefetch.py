"""
Engram 推理 prefetch 时序模拟（CPU / 逻辑时钟）。

对照 Tech Report §2.4.2 / §3.1.3：
  - 查表下标只依赖 token 序列 → 可提前算
  - host 侧表 + 后台 RDMA GET
  - 第 1 个 Engram 模块的 prefetch 与第 1 个 Transformer block 计算重叠
  - 第 2 个模块（layer 14）在用到前完成 wait

运行：
  python3 models/deepseek-v4.1-flash/toy_engram_prefetch.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


def ngram_index(token_ids: torch.Tensor, order: int, table_size: int) -> torch.Tensor:
    """单头教学 hash：[B,T] → [B,T]。"""
    b, t = token_ids.shape
    acc = torch.ones(b, t, dtype=torch.long)
    for k in range(order):
        shifted = torch.nn.functional.pad(token_ids, (order - 1, 0), value=0)[:, k : k + t]
        acc = (acc * 131 + shifted) % table_size
    return acc


@dataclass
class TimelineEvent:
    t: int
    name: str
    detail: str


@dataclass
class PrefetchHandle:
    module_id: int
    indices: torch.Tensor
    ready_at: int
    payload: torch.Tensor | None = None


@dataclass
class EngramRuntime:
    """两张 host 表 + 逻辑 RDMA 延迟。"""

    table_size: int = 64
    emb_dim: int = 16
    rdma_latency: int = 3  # 逻辑时钟：发起后多久 ready
    events: List[TimelineEvent] = field(default_factory=list)
    clock: int = 0
    host_tables: Dict[int, nn.Embedding] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for mid in (0, 1):
            self.host_tables[mid] = nn.Embedding(self.table_size, self.emb_dim)

    def tick(self, amount: int = 1) -> None:
        self.clock += amount

    def log(self, name: str, detail: str) -> None:
        self.events.append(TimelineEvent(self.clock, name, detail))

    def start_prefetch(self, module_id: int, token_ids: torch.Tensor, order: int = 2) -> PrefetchHandle:
        idxs = ngram_index(token_ids, order=order, table_size=self.table_size)
        ready = self.clock + self.rdma_latency
        self.log("prefetch_start", f"module={module_id} idx_shape={tuple(idxs.shape)} ready_at={ready}")
        return PrefetchHandle(module_id=module_id, indices=idxs, ready_at=ready)

    def wait(self, handle: PrefetchHandle) -> torch.Tensor:
        if self.clock < handle.ready_at:
            wait = handle.ready_at - self.clock
            self.log("prefetch_wait", f"module={handle.module_id} stall={wait}")
            self.tick(wait)
        else:
            self.log("prefetch_hit", f"module={handle.module_id} already_ready")
        table = self.host_tables[handle.module_id]
        payload = table(handle.indices)
        handle.payload = payload
        self.log("prefetch_done", f"module={handle.module_id} emb={tuple(payload.shape)}")
        return payload


def simulate_decode_step(token_ids: torch.Tensor, rdma_latency: int = 3) -> List[TimelineEvent]:
    """一层 decode step 的重叠：先发 module0 prefetch，再跑 block0，再 wait。"""
    rt = EngramRuntime(rdma_latency=rdma_latency)

    # 下标只依赖 tokens：step 一开始就能发
    h0 = rt.start_prefetch(0, token_ids)
    h1 = rt.start_prefetch(1, token_ids)  # layer14 用；可更早发

    # block 0 计算（耗时 4）——与 module0 RDMA 重叠
    rt.log("compute", "transformer_block_0 start")
    rt.tick(4)
    rt.log("compute", "transformer_block_0 end")

    emb0 = rt.wait(h0)
    assert emb0.shape[-1] == rt.emb_dim

    # 中间层 1..13（耗时 10）——继续盖住 module1 的 RDMA
    rt.log("compute", "blocks_1_to_13 start")
    rt.tick(10)
    rt.log("compute", "blocks_1_to_13 end")

    emb1 = rt.wait(h1)
    assert emb1.shape == emb0.shape

    rt.log("compute", "block_14 uses engram_module_1")
    return rt.events


def main() -> None:
    ids = torch.randint(0, 50, (1, 8))
    events = simulate_decode_step(ids, rdma_latency=3)
    print("=== timeline ===")
    for e in events:
        print(f"t={e.t:2d}  {e.name:<16} {e.detail}")

    # 断言：module0 wait 时不应额外 stall（block0 耗时 4 > latency 3）
    waits = [e for e in events if e.name == "prefetch_wait" and "module=0" in e.detail]
    assert not waits, waits
    hits = [e for e in events if e.name == "prefetch_hit" and "module=0" in e.detail]
    assert hits, "module0 should be ready after block0"

    # module1：总计算到 wait 前 clock=4+10=14 >> 3，也应 hit
    waits1 = [e for e in events if e.name == "prefetch_wait" and "module=1" in e.detail]
    assert not waits1

    # 若 latency 很大，则会出现 stall
    events_slow = simulate_decode_step(ids, rdma_latency=20)
    stalls = [e for e in events_slow if e.name == "prefetch_wait"]
    assert stalls, "large RDMA latency must stall"
    print("\nslow-path stalls:")
    for e in stalls:
        print(f"t={e.t:2d}  {e.detail}")

    print("\nself-check OK")


if __name__ == "__main__":
    main()
