#!/usr/bin/env python3
"""CPU 复算：MseLoss golden、当前 tiling 选核，以及 ProcessElementwise 的 tile 切分。"""

from math import ceil


FIXED_AIV_CORE_NUM = 40
MS_TILE = 4096
BLOCK_COST_US = 0.22
BARRIER_COST_US = 2.5
CORE_BW_BYTES_US = 47500.0


def mse_loss(self, target, reduction=1):
    sq = [(float(a) - float(b)) ** 2 for a, b in zip(self, target)]
    if reduction == 0:
        return sq
    if reduction == 1:
        return [sum(sq) / len(sq)]
    return [sum(sq)]


def pick_cores(total_num, is_half, is_reduce):
    align_elem = 16 if is_half else 8
    esize = 2 if is_half else 4
    total_blocks = ceil(total_num / align_elem) if total_num > 0 else 0
    max_cores = total_blocks if total_blocks < FIXED_AIV_CORE_NUM else FIXED_AIV_CORE_NUM
    if max_cores < 1:
        max_cores = 1

    if is_reduce:
        bytes_ = float(total_num) * float(esize) * 2.0
        best_cost = BLOCK_COST_US + bytes_ / CORE_BW_BYTES_US
        best_b = 1
        for b in range(2, max_cores + 1):
            cost = BLOCK_COST_US * b + BARRIER_COST_US + bytes_ / (CORE_BW_BYTES_US * b)
            if cost < best_cost:
                best_cost = cost
                best_b = b
        cores = best_b
    else:
        bytes_ = float(total_num) * float(esize) * 3.0
        best_cost = 1e30
        best_b = 1
        for b in range(1, max_cores + 1):
            cost = BLOCK_COST_US * b + bytes_ / (CORE_BW_BYTES_US * b)
            if cost < best_cost:
                best_cost = cost
                best_b = b
        cores = best_b

    ws_bytes = (cores + 1) * 64 if is_reduce and cores > 1 else 0
    scale = 1.0 / float(total_num) if is_reduce and total_num > 0 else 1.0
    # reduction==2 uses scale=1; caller passes is_reduce only, so keep mean default here.
    return {
        "align_elem": align_elem,
        "total_blocks": total_blocks,
        "max_cores": max_cores,
        "cores": cores,
        "ws_bytes": ws_bytes,
        "scale_if_mean": scale,
        "best_cost": best_cost,
    }


def split_core(total_num, cores, block_idx, align_elem):
    total_blocks = (total_num + align_elem - 1) // align_elem
    base = total_blocks // cores
    rem = total_blocks % cores
    b_start = block_idx * base + (block_idx if block_idx < rem else rem)
    b_count = base + (1 if block_idx < rem else 0)
    start = b_start * align_elem
    end = start + b_count * align_elem
    if end > total_num:
        end = total_num
    if start > total_num:
        start = total_num
    count = end - start if end > start else 0
    return start, count


def tiles(count, tile=MS_TILE):
    pos = 0
    rem = count
    out = []
    while rem > 0:
        cur = rem if rem < tile else tile
        aligned = ((cur + 7) // 8) * 8
        out.append((pos, cur, aligned))
        pos += cur
        rem -= cur
    return out


def main():
    self = [1.0, -2.0, 3.0, 0.5, -0.5, 4.0, -1.0, 2.0]
    target = [0.0, -1.0, 1.0, 0.0, 0.5, 1.0, -2.0, 0.0]
    none = mse_loss(self, target, 0)
    mean = mse_loss(self, target, 1)
    summed = mse_loss(self, target, 2)
    print("elementwise", none)
    print("mean", mean[0])
    print("sum", summed[0])

    sample = pick_cores(8, False, True)
    print(
        "sample_tiling",
        "cores={cores} ws={ws_bytes} scale={scale_if_mean:.6f} key=3".format(**sample),
    )

    reduce_big = pick_cores(100000, False, True)
    print(
        "reduce_100000",
        "cores={cores} ws={ws_bytes} cost={best_cost:.6f}".format(**reduce_big),
    )
    start, count = split_core(100000, reduce_big["cores"], 0, 8)
    print("core0_range", start, count)
    start8, count8 = split_core(100000, reduce_big["cores"], 8, 8)
    print("core8_range", start8, count8)

    ew = pick_cores(5000, False, False)
    print("elementwise_5000", "cores={cores} cost={best_cost:.6f}".format(**ew))
    print("core_with_5000_tiles", tiles(5000))


if __name__ == "__main__":
    main()
