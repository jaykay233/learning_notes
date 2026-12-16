#!/usr/bin/env python3
"""Chip hierarchy counts for the H100 and B200 floorplan lesson.

TPC holds 2 SMs on GH100 and on the Blackwell package used here.
H100 totals come from the Hopper architecture blog. The 148 enabled
SMs and 8 GPCs on B200 come from public measurements and the
scheduling paper, which the script labels as counts rather than as
NVIDIA product-page figures. The H200 split is the majority pattern
measured on 28 H200 GPUs.
"""


def tpc_count(sm_count: int) -> int:
    if sm_count % 2 != 0:
        raise ValueError("SM count must be even on these 2-SM/TPC datacenter GPUs")
    return sm_count // 2


def main() -> None:
    rows = [
        ("GH100 full die", 8, 9, 144, 60),
        ("H100 SXM", 8, None, 132, 50),
        ("H100 PCIe", None, None, 114, 50),
        ("GB100 full package", 8, 10, 160, None),
        ("B200 enabled", 8, None, 148, 126),
    ]
    print("name                  GPC  TPC/GPC full  SM   TPC   L2_MB")
    for name, gpc, tpc_per_gpc, sm, l2 in rows:
        tpc = tpc_count(sm)
        gpc_text = "-" if gpc is None else str(gpc)
        width = "-" if tpc_per_gpc is None else str(tpc_per_gpc)
        l2_text = "-" if l2 is None else str(l2)
        print(f"{name:<22} {gpc_text:>3}  {width:>12}  {sm:>3}  {tpc:>3}  {l2_text:>5}")

    common_h200 = [16, 16, 16, 16, 16, 16, 18, 18]
    print()
    print("one measured H200 split:", common_h200, "sum", sum(common_h200))
    print("H100 SXM disabled SM:", 144 - 132)
    print("B200 disabled SM:", 160 - 148)


if __name__ == "__main__":
    main()
