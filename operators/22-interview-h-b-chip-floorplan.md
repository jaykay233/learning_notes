# 算子面试：H 卡和 B 卡的芯片排布

```text
本次讲解位置
章节：算子开发与编译器面试
小节：GPU 体系结构与 CUDA 基础（Q1–Q30）
知识点：H100 / H200 与 B200 的 die、GPC、TPC、SM、L2、HBM 排布
上次：Q1 · SM 内部部件，以及 CUDA Core、Tensor Core、Register File
下次：GPC 与 TPC 的分工，然后才是 Q2 · Grid、Block、Thread、Warp
PTX：本课停在芯片层次。cluster 落在同一 GPC，对应硬件放置范围
```

## 为什么现在讲这个

Q1 打开的是一颗 SM。block 启动之后会被放到某一颗 SM 上，这颗 SM 属于某个 TPC、某个 GPC。L2 和 HBM 按分区摆放，B200 还把两颗 die 收成一块 GPU。cluster 能不能一起跑、一次 L2 访问算本地还是远端，都由这张排布决定。只报 SM 总数，这些放置约束对不上。

## 进度

- [x] Q1 · SM 内部部件
- [x] H 卡与 B 卡的芯片排布
- [x] GPC 与 TPC 的分工
- [ ] Q2 · Grid / Block / Thread / Warp
- [ ] Q3–Q30 · 其余 CUDA 基础

## 两代卡共用的层次

计算单元从外到内是：

```text
GPU
 └── GPC    一组物理上靠近的 SM
      └── TPC   Hopper 与 Blackwell 数据中心卡上都是 2 颗 SM
           └── SM    Q1 里的那颗计算单元
```

数据路径是：

```text
SM 的 L1 / shared memory
    → crossbar
    → L2 分区
    → 内存控制器
    → HBM 堆栈
```

Hopper 架构说明把 GPC 写成硬件层次里始终靠在一起的一组 SM。thread block cluster 里的 block 保证同时调度，并且在同一 GPC 的 SM 上运行。同一 GPC 内有 SM 到 SM 的网络，cluster 里的线程用分布式 shared memory 直接读写其他 block 的 shared memory。

## H 卡：一颗 GH100

Hopper 架构说明给出 GH100 的工艺和满配层次：TSMC 4N，800 亿晶体管，die 面积 814 mm²。

| 项目 | 完整 GH100 | H100 SXM | H100 PCIe |
|---|---:|---:|---:|
| GPC | 8 | 8 | 7 或 8 |
| TPC | 72 | 66 | 57 |
| 每 TPC 的 SM | 2 | 2 | 2 |
| 启用 SM | 144 | 132 | 114 |
| 每 SM 的 FP32 core | 128 | 128 | 128 |
| L2 | 60 MB | 50 MB | 50 MB |
| HBM | 6 个堆栈位，12 个 512-bit 控制器 | 5 堆 HBM3，10 个控制器，80 GB | 5 堆 HBM2e，10 个控制器，80 GB |
| 显存接口 |  | 5120-bit HBM3 | 5120-bit HBM2e |
| NVLink | 第四代 | SXM 900 GB/s | PCIe 卡另计 |

验算：满配 `8 × 9 × 2 = 144`。H100 SXM 启用 `66 × 2 = 132`，比满配少 12 颗 SM，也就是少 6 个 TPC。NVIDIA 公布的是 8 个 GPC 和 66 个 TPC 的总数。`132 / 8 = 16.5`，说明出货芯片上各 GPC 留下的 TPC 数可以不同。

H100 SXM 产品页写 80 GB HBM3、3.35 TB/s、NVLink 900 GB/s、FP32 67 TFLOPS。同一页的 H100 架构说明写 SXM 带宽超过 3 TB/s、PCIe 版超过 2 TB/s。产品表上的 3.35 TB/s 是后来的出货数字。

L2 用分区 crossbar。和某个 L2 分区直接相连的 GPC，访问落在该分区里的数据走更近的路径。软件看到的仍是一份 50 MB L2。

## H200：同一代 Hopper，显存换成 HBM3e

NVIDIA H200 产品页写：H200 基于 Hopper，H200 SXM 有 141 GB HBM3e、4.8 TB/s，NVLink 900 GB/s，FP32 67 TFLOPS。这组 FP32 峰值和 H100 SXM 产品页相同。H200 产品页没有重写 SM 数和 L2 容量。

调度测量论文 arXiv:2609.24270 在 H200 上测到 132 颗启用 SM、8 个 GPC。该文 Table 1 把 H200 的 L2 写成 60 MB；NVIDIA 对 132 SM 的 H100 SXM 写的是 50 MB。两份口径并列保留：SM 数以这篇论文的测量为准，L2 以 NVIDIA 对同档 GH100 启用配置的 50 MB，以及论文表里的 60 MB，分别标注来源。

H200 NVL 是另一档板卡：同一产品页写 FP32 60 TFLOPS，TDP 最高 600 W，SXM 最高 700 W。

## B 卡：两颗 die 合成一块 GPU

NVIDIA Blackwell 架构页写：Blackwell GPU 有 2080 亿晶体管，工艺是 TSMC 4NP。所有 Blackwell 产品都是两颗达到光罩上限的 die，用 10 TB/s 的片间互联接成一块统一 GPU。公开拆解和测量把这条互联叫作 NV-HBI。

计算层次仍是 GPC、TPC、SM。启用 SM 数 148 出现在 Chips and Cheese 对 B200 的测量，以及 arXiv:2609.24270 的 Table 1：每颗 die 物理 80 颗，启用 74 颗，合计 148。NVIDIA 的 Blackwell 架构页和 HGX B200 数据表没有印 SM 数。

| 项目 | 满配双 die | 出货 B200 |
|---|---:|---:|
| die | 2 | 2 |
| 片间互联 | 10 TB/s | 10 TB/s |
| SM | 160，每 die 80 | 148，每 die 74 |
| GPC | 论文 Table 1 记 4×2 | 同左 |
| 满配时每 GPC | 论文 Figure 2 写 10 个 TPC、20 颗 SM | 出货后按 TPC 关闭，各 GPC 启用数随芯片而变 |
| 每 SM | 128 个 FP32，4 个 Tensor Core | 同左 |

验算：`8 × 10 × 2 = 160`。启用后平均 `148 / 8 = 18.5`。论文 Figure 2 写 Hopper 每 GPC 满配 9 个 TPC，B200 每 GPC 满配 10 个 TPC。

Blackwell 调优指南：compute capability 10.0 每 SM 最多 64 个 warp、32 个 block、65,536 个 32 位寄存器，shared memory 最高 228 KB，单 block 最高 227 KB，L1/shared 统一池 256 KB。B200 支持 HBM3 和 HBM3e，容量最高 180 GB。同一指南把 126 MB L2 写在 GB200 GPU 上。Chips and Cheese 测到 B200 的 L2 约为 126 MB。

显存 SKU 要分开报。NVIDIA Blackwell 数据表 HGX B200 一列是 180 GB HBM3E、7.7 TB/s。GB200 一列是 186 GB HBM3E、8 TB/s。同一数据表的关键特性写 HGX B200 的 GPU 间 NVLink 为 1,800 GB/s。调优指南的“最高 180 GB”对应 B200 这一档容量上限。

L2 在软件里仍是一份地址空间。Chips and Cheese 的指针追踪把 B200 的 L2 看成两个大分区，直接相连的分区延迟约 150 ns，跨分区后延迟上升，并认为这两个分区对应两颗 die。调度论文测到两个 memory-affinity 分区：H200 的本地/远端 L2 约 309 / 466 cycle，B200 约 364 / 725 cycle。B200 的 HBM 本地/远端约 552 / 920 cycle。论文还看到 B200 本地 HBM 延迟有一对靠得很近的峰，说明 die 内部的 L2 还可能再分；这一层分区边界单靠延迟分不开。

## 三档对照

| | H100 SXM | H200 SXM | HGX B200 |
|---|---|---|---|
| 硅片 | 单 die GH100 | 单 die GH100 | 双 die，10 TB/s 片间互联 |
| 启用 SM | NVIDIA：132 | 测量：132 | 测量与论文：148 |
| GPC | NVIDIA：8 | 测量：8 | 论文 Table 1：8 |
| L2 | NVIDIA：50 MB | 产品页未写；论文表写 60 MB | 测量约 126 MB；调优指南写 GB200 126 MB |
| HBM | 80 GB HBM3，3.35 TB/s | 141 GB HBM3e，4.8 TB/s | 180 GB HBM3E，7.7 TB/s |
| 卡间 NVLink | 900 GB/s | 900 GB/s | 1.8 TB/s |

## 排布数字能直接推出的结论

1. 这几档数据中心卡的白皮书写 `2 SMs/TPC`，启用 SM 数因此是偶数。H100 SXM 的 132 对应 66 个 TPC。B200 的 148 对应 74 个 TPC。V100 白皮书的对照表里，Tesla K40 是 15 颗 SM、15 个 TPC，每个 TPC 1 颗 SM。偶数结论跟着 `2 SMs/TPC` 这一档层次走。
2. cluster 里的 block 落在同一 GPC。Hopper 满配 GPC 有 18 颗 SM。出货芯片上，论文测到 28 颗 H200 里有 23 颗是 6 个 16-SM GPC 加 2 个 18-SM GPC：`6 × 16 + 2 × 18 = 132`。另外 5 颗的切分更不均匀，最小 GPC 可以低到 10 颗 SM。
3. 论文写 CUTLASS 在 H200 上把 size-8 cluster 的上限配成 15：7 个完整 GPC 各放 2 个，最小 GPC 放 1 个。cluster 数量跟最小那个 GPC 的可用 SM 走。
4. H100 / H200 的远端访问是同一颗 die 上的另一个 L2 分区。B200 的远端还可以是另一颗 die。论文里 B200 远端 L2 从约 364 cycle 升到约 725 cycle。

可运行计数：

```bash
python3 operators/code/cuda/chip_floorplan_counts.py
```

这段程序只核对层次乘法，不读取 GPU。本次运行输出：

```text
name                  GPC  TPC/GPC full  SM   TPC   L2_MB
GH100 full die           8             9  144   72     60
H100 SXM                 8             -  132   66     50
H100 PCIe                -             -  114   57     50
GB100 full package       8            10  160   80      -
B200 enabled             8             -  148   74    126

one measured H200 split: [16, 16, 16, 16, 16, 16, 18, 18] sum 132
H100 SXM disabled SM: 12
B200 disabled SM: 12
```

脚本里的 H200 切分就是上面那 23 颗卡的众数。B200 那一行的 126 MB 取测量和 GB200 调优指南的同一档容量，用来核对加法；NVIDIA 调优指南的原句主语是 GB200。

## 放置错了会看到什么

| 现象 | 对应的排布原因 |
|---|---|
| cluster 启动失败，或 size 大于 2 的 cluster 只出现在一部分 SM 上 | block 需要同一 GPC 同时可用；论文还测到 floorsweep 后被重新编号的 SM 不承接 size 大于 2 的 cluster |
| 同样 SM 数量的 kernel，换一组 SM 后变慢 | 分到的 GPC 启用 SM 数不同，或数据落在远端 L2 分区 |
| B200 上工作集刚超过一半 L2，延迟跳一档 | 访问开始跨到另一颗 die 的 L2 分区 |
| 把 HGX B200 的带宽写成 8 TB/s，和板卡规格对不上 | 8 TB/s 写在 GB200 的 186 GB 那一列；HGX B200 数据表写 7.7 TB/s |

## 自检

1. H100 SXM 有多少 GPC、多少 TPC、多少 SM？满配 GH100 呢？
2. 132 除以 8 得到 16.5，这和“H100 SXM 有 8 个 GPC”如何同时成立？
3. H200 SXM 相对 H100 SXM，产品页上变了哪几项？SM 数来自哪里？
4. B200 的 148 和 160 分别是什么？两颗 die 之间靠什么连？
5. HGX B200 和 GB200 的 HBM 容量、带宽分别是多少？一次 L2 访问在 B200 上的远端可以远到哪里？

答案：

1. SXM 是 8 GPC、66 TPC、132 SM。满配是 8 GPC、72 TPC、144 SM。
2. 关闭按 TPC 发生，各 GPC 留下的 TPC 数可以不同。NVIDIA 公布的总数仍是 8 个 GPC、132 颗 SM。
3. 产品页上的变化是 141 GB HBM3e 和 4.8 TB/s；FP32 仍是 67 TFLOPS，NVLink 仍是 900 GB/s。132 SM 来自调度论文对 H200 的测量，H200 产品页没有印 SM 数。
4. 160 是两颗 die 的物理 SM，148 是启用 SM。互联带宽是 10 TB/s，软件看到一块 GPU。
5. HGX B200 是 180 GB、7.7 TB/s。GB200 是 186 GB、8 TB/s。远端可以是另一颗 die 上的 L2 分区。

## 下一知识点

先分清 GPC 和 TPC：TPC 是 2 颗 SM 的成对单位，GPC 是 cluster 共同调度的范围。见 [23-interview-gpc-vs-tpc.md](23-interview-gpc-vs-tpc.md)。

其后才是 Q2：Grid 由 Block 组成，Block 整块放到一颗 SM 上，Block 内再按 32 个线程切成 Warp。GPC 和 TPC 说明硬件分组；Q2 再把软件层级和硬件调度单位分开。
