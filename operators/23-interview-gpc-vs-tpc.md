# 算子面试：GPC 和 TPC 各管什么

```text
本次讲解位置
章节：算子开发与编译器面试
小节：GPU 体系结构与 CUDA 基础（Q1–Q30）
知识点：GPC 与 TPC 的包含关系、硬件内容和调度范围
上次：H 卡与 B 卡的芯片排布
下次：Q2 · Grid、Block、Thread、Warp 的层级，以及 warp 宽度为什么是 32
PTX：本课停在 GPC 放置范围。cluster 的 block 同驻一个 GPC
```

## 为什么现在讲这个

上一课把芯片排成 GPU、GPC、TPC、SM。两层名字都带着 cluster，层次表也只写了“GPC 里有 TPC、TPC 里有 2 颗 SM”。cluster 能不能一起跑，看的是 GPC。良率关闭时少掉的是 TPC。把这两层当成同一种“SM 分组”，cluster 上限和 `132 / 8 = 16.5` 会对不上。

## 进度

- [x] Q1 · SM 内部部件
- [x] H 卡与 B 卡的芯片排布
- [x] GPC 与 TPC 的分工
- [ ] Q2 · Grid / Block / Thread / Warp
- [ ] Q3–Q30 · 其余 CUDA 基础

## 先看包含关系

H100 这类数据中心卡上，三层是套在一起的：

```text
GPC
 ├── TPC 0: SM + SM
 ├── TPC 1: SM + SM
 └── TPC k: SM + SM
```

```mermaid
flowchart TB
  gpc["一个 GPC：一组物理上靠近的 SM"]
  tpc0["TPC"]
  tpc1["TPC"]
  tpcn["更多 TPC"]
  sm0["SM"]
  sm1["SM"]
  sm2["SM"]
  sm3["SM"]
  gpc --> tpc0
  gpc --> tpc1
  gpc --> tpcn
  tpc0 --> sm0
  tpc0 --> sm1
  tpc1 --> sm2
  tpc1 --> sm3
```

NVIDIA 数据中心白皮书写的全称是：

- GPC：GPU Processing Cluster
- TPC：Texture Processing Cluster

CUDA 编程指南的硬件模型把 GPC 展开成 Graphics Processing Cluster；写 thread block cluster 时又展开成 GPU Processing Cluster。两处都是 NVIDIA 文档里的全称。

Volta 白皮书写：每个 GPC 有 7 个 TPC，每个 TPC 包含 2 颗 SM。Hopper 白皮书对 GH100 写的是每 TPC 2 颗 SM，满配每个 GPC 9 个 TPC。

## 两层各自装什么

TPC 是 SM 的成对单位。Hopper 和 Ampere 数据中心卡的架构表都写 `2 SMs/TPC`。H100 SXM 的 66 个 TPC 对应 `66 × 2 = 132` 颗 SM。PCIe 版 57 个 TPC 对应 114 颗 SM。

GPC 是 TPC 外面那一层。满配 GH100 每个 GPC 有 9 个 TPC，也就是 `9 × 2 = 18` 颗 SM。Hopper 架构说明把 GPC 写成硬件层次里始终物理靠近的一组 SM。同一 GPC 里有 SM 到 SM 的网络。L2 的分区 crossbar 把靠近某个分区的 GPC 接到该分区。

名字里的 Texture 和 Graphics 来自图形管线。Volta GV100 的纹理单元写在 SM 里，每颗 SM 4 个。Ampere GA102 图形白皮书写：每个 GPC 有专用 Raster Engine，GA10x 起 GPC 里还有 ROP 分区；每个 TPC 有 2 颗 SM 和 1 个 PolyMorph Engine；纹理单元在 SM 里。H100 白皮书写：SXM 和 PCIe 两档都只有 2 个 TPC 带图形能力，能跑 vertex、geometry、pixel shader。数据中心算子课要记住的是计算侧的包含关系和调度范围；图形前端的 Raster、PolyMorph 以对应架构白皮书为准，H100 计算卡按“只有 2 个 TPC 带图形能力”来报。

## 调度时两层的范围不同

CUDA 编程模型里，一个 thread block 的全部线程在同一颗 SM 上执行。

从 compute capability 9.0 起，thread block cluster 是可选的上一层。CUDA 编程指南写：cluster 里的全部 block 保证同时调度到同一个 GPC 上，并且可以用分布式 shared memory 读写 cluster 内其他 block 的 shared memory。可移植的 cluster 大小上限是 8；H100 架构表写每个 cluster 最多 16 个 block。

编程指南的硬件模型和 cluster 规则都点到 GPC。CUDA 启动配置里没有 TPC 维度。TPC 出现在架构白皮书的计数表，以及良率关闭的粒度上。调度论文 arXiv:2609.24270 写：GH100 良率关闭会永久关掉各 GPC 里选定的 TPC，H200 因此留下 132 颗 SM、8 个 GPC。

| | TPC | GPC |
|---|---|---|
| 官方全称 | Texture Processing Cluster | GPU Processing Cluster，CUDA 硬件模型也写 Graphics Processing Cluster |
| 里面是什么 | 数据中心卡上 2 颗 SM | 多个 TPC |
| H100 满配 | 72 个 TPC | 8 个 GPC，每 GPC 9 个 TPC |
| H100 SXM 启用 | 66 个 TPC | 8 个 GPC |
| CUDA 直接约束 | 启动配置不选 TPC | 一个 block 在一颗 SM；一个 cluster 在一个 GPC |
| 片上协作 | 两颗 SM 成对计数 | SM 到 SM 网络、cluster 屏障、分布式 shared memory |
| 和 L2 的关系 | 白皮书按 SM / GPC 描述访存 | 靠近某 L2 分区的 GPC 接到该分区 |

## 用 H100 SXM 把范围算一遍

已知：

- 满配：`8 GPC × 9 TPC × 2 SM = 144 SM`
- SXM 启用：`66 TPC × 2 = 132 SM`
- 关掉的 TPC：`72 - 66 = 6`
- 满配每个 GPC：18 颗 SM
- 启用后平均每个 GPC：`132 / 8 = 16.5` 颗 SM

一个 `clusterDim = 8` 的 cluster 要 8 个 block 同时驻留。每个 block 占一颗 SM，所以这 8 颗 SM 必须落在同一个 GPC 里。

中间量：

| 量 | 算法 | 结果 |
|---|---|---:|
| cluster 需要的 SM | 每个 block 一颗 SM | 8 |
| 若每个 TPC 的两颗 SM 都放进这个 cluster | `8 / 2` | 4 个 TPC |
| 满配 GPC 能提供的 SM | `9 × 2` | 18 |
| 8 是否装进满配 GPC | `8 ≤ 18` | 能 |

cluster 的 8 颗 SM 可以来自同一个 GPC 里的多个 TPC。GPC 的范围比一个 TPC 大。TPC 只保证自己那 2 颗 SM 是一对；cluster 保证的范围是整个 GPC。

size-8 cluster 要某个 GPC 至少还有 8 颗可用 SM。上一课的测量里，部分 H200 的最小 GPC 低到 10 颗 SM，10 仍大于 8。CUTLASS 在 H200 上按最小 GPC 把 size-8 cluster 上限配成 15，算法写在上一课。

可运行计数：

```bash
python3 operators/code/cuda/gpc_tpc_scope.py
```

这段程序只做层次乘法，不读取 GPU。本次运行输出：

```text
SM per TPC: 2
full GH100 SM: 144
H100 SXM enabled SM: 132
disabled TPC on H100 SXM: 6
full SM per GPC: 18
average enabled SM per GPC: 16.5
cluster blocks: 8
SMs needed inside one GPC: 8
TPCs if each cluster block uses both SMs of a TPC: 4
fits in a full 18-SM GPC: True
```

## 范围用错时看到的现象

| 现象 | 对应的层次 |
|---|---|
| 普通 kernel 的两个 block 落在不同 GPC，结果仍正确 | 没有声明 cluster 时，block 之间本来就可以分到任意 SM |
| 声明了 cluster 之后，block 必须同时在跑，并且能访问彼此的 shared memory | 这些 block 被放到同一个 GPC |
| 按 TPC 数去估 cluster 能跨多少颗 SM | 一个 TPC 只有 2 颗 SM；cluster 的上限按 GPC 里同时可用的 SM 算 |
| 同一 SKU 的两张 H100，各 GPC 的 SM 数不同 | 良率关闭按 TPC 发生，总数仍是 66 个 TPC、132 颗 SM |

## 自检

1. H100 上一个 TPC 有几颗 SM？满配一个 GPC 有几个 TPC、几颗 SM？
2. GPC 和 TPC 的 NVIDIA 全称分别是什么？纹理单元在 Volta 之后写在哪一层？
3. 一个普通 thread block 落在哪一层？一个 thread block cluster 落在哪一层？
4. H100 SXM 启用 66 个 TPC。SM 数是多少？平均每个 GPC 多少颗 SM？
5. `clusterDim = 8` 时，这 8 个 block 需要几颗 SM，这些 SM 必须同属哪一层？

答案：

1. 2 颗。满配 9 个 TPC、18 颗 SM。
2. TPC 是 Texture Processing Cluster。GPC 在数据中心白皮书里是 GPU Processing Cluster，CUDA 硬件模型也写 Graphics Processing Cluster。Volta 白皮书把每 SM 4 个纹理单元写在 SM 里。
3. block 落在一颗 SM。cluster 落在一个 GPC。
4. `66 × 2 = 132`。平均 `132 / 8 = 16.5`。
5. 8 颗 SM，必须同属一个 GPC。

## 下一知识点

Q2：Grid 由 Block 组成，Block 整块放到一颗 SM 上，Block 内再按 32 个线程切成 Warp。GPC 和 TPC 说明硬件把 SM 怎样分组；Q2 再把软件的 Grid、Block、Warp 和这些硬件单位分开。
