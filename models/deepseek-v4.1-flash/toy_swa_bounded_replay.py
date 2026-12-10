"""
SWA Bounded Replay 公式与代价复算（CPU）。

对照 Tech Report §3.2.2 与 models/deepinfer/swa-bounded-replay.md。

运行：
  python3 models/deepseek-v4.1-flash/toy_swa_bounded_replay.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class WindowSpan:
    start: int
    end: int  # inclusive

    @property
    def length(self) -> int:
        return self.end - self.start + 1


def exact_swa_window(i: int, window: int) -> WindowSpan:
    """J_exact(i) = [max(0, i-W+1), i]."""
    return WindowSpan(start=max(0, i - window + 1), end=i)


def bounded_swa_window(i: int, window: int, replay_start: int) -> WindowSpan:
    """J_bounded(i; s) = [max(s, i-W+1), i], i >= s."""
    if i < replay_start:
        raise ValueError("query before replay segment")
    return WindowSpan(start=max(replay_start, i - window + 1), end=i)


def missing_prefix(exact: WindowSpan, bounded: WindowSpan) -> int:
    """精确窗口里、有界窗口看不到的 token 数。"""
    if bounded.start <= exact.start:
        return 0
    return bounded.start - exact.start


def exact_rebuild_tokens(num_layers: int, window: int) -> int:
    """精确重建 L 层 SWA：依赖链上界 L * W 个 token。"""
    return num_layers * window


def bounded_rebuild_tokens(window: int) -> int:
    """有界重放：只重放最近 W 个 token。"""
    return window


def token_layer_work(num_tokens: int, num_layers: int) -> int:
    return num_tokens * num_layers


def hit_length_cap(prompt_len: int, window: int, backtrack: int) -> int:
    """YOCO truncation：L_max = L - (W + B)。"""
    return prompt_len - (window + backtrack)


def trace_windows(
    positions: List[int],
    window: int,
    replay_start: int,
) -> List[Tuple[int, WindowSpan, WindowSpan, int]]:
    rows = []
    for i in positions:
        exact = exact_swa_window(i, window)
        bounded = bounded_swa_window(i, window, replay_start)
        rows.append((i, exact, bounded, missing_prefix(exact, bounded)))
    return rows


def main() -> None:
    # 报告量级：decoder 20 层，W=128；有界 vs 精确
    layers = 20
    window = 128
    exact_tok = exact_rebuild_tokens(layers, window)
    bound_tok = bounded_rebuild_tokens(window)
    exact_work = token_layer_work(exact_tok, layers)
    bound_work = token_layer_work(bound_tok, layers)

    print("=== rebuild cost (decoder-scale) ===")
    print(f"exact tokens     = {layers}*{window} = {exact_tok}")
    print(f"bounded tokens   = {window}")
    print(f"exact token-layer  ≈ {exact_work}")
    print(f"bounded token-layer≈ {bound_work}")
    print(f"work ratio       = {bound_work}/{exact_work} = {bound_work/exact_work:.4f}")

    assert exact_tok == 2560
    assert bound_tok == 128
    assert exact_work == 51200
    assert bound_work == 2560

    # 窗口数值例子：s=1000, W=128
    s = 1000
    rows = trace_windows([1000, 1063, 1127], window=window, replay_start=s)
    print("\n=== window trace W=128 s=1000 ===")
    for i, exact, bounded, miss in rows:
        print(
            f"i={i}: exact=[{exact.start},{exact.end}]({exact.length}) "
            f"bounded=[{bounded.start},{bounded.end}]({bounded.length}) "
            f"missing={miss}"
        )

    assert rows[0][1] == WindowSpan(873, 1000)
    assert rows[0][2] == WindowSpan(1000, 1000)
    assert rows[0][3] == 127
    assert rows[1][3] == 64
    assert rows[2][1].length == 128 and rows[2][2].length == 128
    assert rows[2][3] == 0  # 位置集合对齐，但表示仍可能受截断污染

    # hit 回退：L=5000, W=128, B=6 → L_max=4866
    l_max = hit_length_cap(5000, window=128, backtrack=6)
    print("\n=== hit cap ===")
    print(f"L_max = 5000 - (128+6) = {l_max}")
    assert l_max == 4866

    print("\nself-check OK")


if __name__ == "__main__":
    main()
