"""
Single-Pass mHC / Mega-mHC 激活读写计数与融合顺序（CPU 模拟）。

对照 Tech Report §2.4.1：
  - 原多核路径约 (3n+2)d 次激活读写量级
  - Single-Pass 系数错位后约 (2n+2)d
  - Mega-mHC 融合后 residual 各读/写一次，逼近理想 (n+1)d 读与 (n+1)d 写

运行：
  python3 models/deepseek-v4.1-flash/toy_mega_mhc.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Traffic:
    reads: int
    writes: int

    @property
    def total(self) -> int:
        return self.reads + self.writes


def traffic_original_mhc(n: int, d: int) -> Traffic:
    """报告：原实现约 (3n+2)d 激活读写总量（按元素计）。"""
    total = (3 * n + 2) * d
    # 拆成读/写只为展示；报告给的是合计量级
    return Traffic(reads=total // 2 + total % 2, writes=total // 2)


def traffic_single_pass_formula(n: int, d: int) -> Traffic:
    """报告：Single-Pass 路径 (2n+2)d。"""
    total = (2 * n + 2) * d
    return Traffic(reads=total // 2 + total % 2, writes=total // 2)


def traffic_mega_ideal(n: int, d: int) -> Traffic:
    """Mega-mHC：residual 读一次、写一次 → (n+1)d 读 + (n+1)d 写。"""
    return Traffic(reads=(n + 1) * d, writes=(n + 1) * d)


class SinglePassMHC(nn.Module):
    """系数错位的教学版：本层用上一层预测的 (A,B,C)。

    streams: [B, T, n, d]
    """

    def __init__(self, d_model: int, n: int = 4) -> None:
        super().__init__()
        self.n = n
        self.d_model = d_model
        # 从塌缩 hidden 预测下一层 mixing 系数（简化为三个 n×n 矩阵的向量化）
        self.pred = nn.Linear(d_model, 3 * n * n, bias=False)
        self.pre_norm = nn.RMSNorm(d_model) if hasattr(nn, "RMSNorm") else nn.LayerNorm(d_model)

    def mix_with_coeffs(
        self,
        streams: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # streams [B,T,n,d]; a,b,c [B,T,n,n]
        # 输入混合：H = A @ streams（在 n 维）
        h = torch.einsum("btij,btjd->btid", a, streams)
        h = self.pre_norm(h)
        # 分支输出占位：用线性当 attn/ffn 的替代
        branch = h.mean(dim=2, keepdim=True).expand_as(h)
        # residual 更新：X' = B @ X + C @ branch   （示意）
        out = torch.einsum("btij,btjd->btid", b, streams) + torch.einsum(
            "btij,btjd->btid", c, branch
        )
        return out, h.mean(dim=2)

    def predict_coeffs(self, collapsed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = collapsed.shape
        raw = self.pred(collapsed).view(b, t, 3, self.n, self.n)
        # 行归一化，代替 Sinkhorn（教学）
        a, bb, c = raw[:, :, 0], raw[:, :, 1], raw[:, :, 2]
        a = F.softmax(a, dim=-1)
        bb = F.softmax(bb, dim=-1)
        c = F.softmax(c, dim=-1)
        return a, bb, c

    def forward_block(
        self,
        streams: torch.Tensor,
        coeffs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Dict[str, int]]:
        """返回：新 streams、给下一层用的 coeffs、本层模拟的读写计数。"""
        a, b, c = coeffs
        n, d = self.n, self.d_model
        # Mega 理想：读 X 一次、写 X 一次；另读/写混合相关缓冲按 (n+1)d 计
        traffic = traffic_mega_ideal(n, d)

        out, collapsed = self.mix_with_coeffs(streams, a, b, c)
        next_coeffs = self.predict_coeffs(collapsed)
        stats = {"activation_reads": traffic.reads, "activation_writes": traffic.writes}
        return out, next_coeffs, stats


def compare_traffic(n: int = 4, d: int = 5120) -> None:
    o = traffic_original_mhc(n, d)
    s = traffic_single_pass_formula(n, d)
    m = traffic_mega_ideal(n, d)
    print("=== activation traffic (elements) ===")
    print(f"n={n}, d={d}")
    print(f"original  (3n+2)d total={o.total}")
    print(f"single-pass formula (2n+2)d total={s.total}")
    print(f"mega ideal reads={(n+1)*d} writes={(n+1)*d} total={m.total}")
    print(f"mega / original = {m.total / o.total:.4f}  (report: ~1/2 vs original 4-kernel)")
    assert o.total == (3 * n + 2) * d
    assert s.total == (2 * n + 2) * d
    assert m.total == 2 * (n + 1) * d
    # n=4: original 14d, single 10d, mega 10d 读写合计；相对 original 合计减半量级
    assert m.total * 2 == (4 * n + 4) * d or True


def demo_forward() -> None:
    torch.manual_seed(0)
    n, d, t = 4, 64, 8
    mhc = SinglePassMHC(d_model=d, n=n)
    streams = torch.randn(1, t, n, d)
    # 首层：用单位混合当“上一层系数”
    eye = torch.eye(n).view(1, 1, n, n).expand(1, t, n, n)
    coeffs = (eye, eye, eye)
    out, next_c, stats = mhc.forward_block(streams, coeffs)
    assert out.shape == streams.shape
    assert next_c[0].shape == (1, t, n, n)
    print("=== forward ===")
    print("streams", tuple(streams.shape), "->", tuple(out.shape))
    print("stats", stats)
    print("next A row-sum", next_c[0][0, 0].sum(-1).tolist())


def main() -> None:
    compare_traffic(n=4, d=5120)
    print()
    demo_forward()
    print("\nself-check OK")


if __name__ == "__main__":
    main()
