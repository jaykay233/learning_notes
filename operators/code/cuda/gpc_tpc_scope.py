#!/usr/bin/env python3
"""GPC and TPC scope counts for the H100 floorplan lesson.

On GH100 a TPC holds 2 SMs. A full GPC holds 9 TPCs. H100 SXM enables
66 TPCs across 8 GPCs. A thread-block cluster is placed inside one GPC.
"""

SM_PER_TPC = 2
FULL_TPC_PER_GPC = 9
H100_SXM_GPC = 8
H100_SXM_TPC = 66
CLUSTER_BLOCKS = 8


def main() -> None:
    full_sm = H100_SXM_GPC * FULL_TPC_PER_GPC * SM_PER_TPC
    enabled_sm = H100_SXM_TPC * SM_PER_TPC
    full_sm_per_gpc = FULL_TPC_PER_GPC * SM_PER_TPC
    disabled_tpc = H100_SXM_GPC * FULL_TPC_PER_GPC - H100_SXM_TPC

    print("SM per TPC:", SM_PER_TPC)
    print("full GH100 SM:", full_sm)
    print("H100 SXM enabled SM:", enabled_sm)
    print("disabled TPC on H100 SXM:", disabled_tpc)
    print("full SM per GPC:", full_sm_per_gpc)
    print("average enabled SM per GPC:", enabled_sm / H100_SXM_GPC)
    print("cluster blocks:", CLUSTER_BLOCKS)
    print("SMs needed inside one GPC:", CLUSTER_BLOCKS)
    print("TPCs if each cluster block uses both SMs of a TPC:", CLUSTER_BLOCKS // SM_PER_TPC)
    print("fits in a full 18-SM GPC:", CLUSTER_BLOCKS <= full_sm_per_gpc)


if __name__ == "__main__":
    main()
