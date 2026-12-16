#!/usr/bin/env python3
"""Resident-block budget for one SM.

Interviews ask occupancy as four caps. This script computes those caps and
the binding limit for the examples in operators/21-interview-sm-structure.md.
"""

from __future__ import annotations


def resident_blocks(
    *,
    threads_per_block: int,
    regs_per_thread: int,
    smem_bytes_per_block: int,
    regs_per_sm: int = 65536,
    max_warps_per_sm: int = 64,
    max_blocks_per_sm: int = 32,
    max_threads_per_sm: int = 2048,
    smem_bytes_per_sm: int,
) -> dict[str, int | str]:
    if threads_per_block % 32 != 0:
        raise ValueError("threads_per_block must be a multiple of the warp width 32")
    if threads_per_block <= 0 or threads_per_block > 1024:
        raise ValueError("threads_per_block must be in 1..1024")

    warps_per_block = threads_per_block // 32
    regs_per_block = threads_per_block * regs_per_thread

    by_regs = regs_per_sm // regs_per_block
    by_smem = smem_bytes_per_sm // smem_bytes_per_block if smem_bytes_per_block else max_blocks_per_sm
    by_warps = max_warps_per_sm // warps_per_block
    by_threads = max_threads_per_sm // threads_per_block
    by_blocks = max_blocks_per_sm

    caps = {
        "registers": by_regs,
        "shared_memory": by_smem,
        "warps": by_warps,
        "threads": by_threads,
        "blocks": by_blocks,
    }
    binding = min(caps, key=caps.get)
    blocks = caps[binding]
    warps = blocks * warps_per_block
    return {
        "warps_per_block": warps_per_block,
        "regs_per_block": regs_per_block,
        **{f"blocks_by_{name}": value for name, value in caps.items()},
        "resident_blocks": blocks,
        "resident_warps": warps,
        "occupancy_percent": round(100.0 * warps / max_warps_per_sm, 1),
        "binding": binding,
    }


def show(title: str, **kwargs: int) -> None:
    result = resident_blocks(**kwargs)
    print(title)
    for key, value in result.items():
        print(f"  {key}: {value}")
    print()


def main() -> None:
    # A100 shared-memory ceiling is 164 KB. H100/B200 ceiling is 228 KB.
    a100_smem = 164 * 1024
    show(
        "A100, 256 threads, 64 regs/thread, 48 KB smem",
        threads_per_block=256,
        regs_per_thread=64,
        smem_bytes_per_block=48 * 1024,
        smem_bytes_per_sm=a100_smem,
    )
    show(
        "A100, 256 threads, 128 regs/thread, 48 KB smem",
        threads_per_block=256,
        regs_per_thread=128,
        smem_bytes_per_block=48 * 1024,
        smem_bytes_per_sm=a100_smem,
    )
    show(
        "H100, 256 threads, 64 regs/thread, 48 KB smem",
        threads_per_block=256,
        regs_per_thread=64,
        smem_bytes_per_block=48 * 1024,
        smem_bytes_per_sm=228 * 1024,
    )


if __name__ == "__main__":
    main()
