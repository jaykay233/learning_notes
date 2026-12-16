# 算子面试 01：SM 里有哪些部件

```text
本次讲解位置
章节：算子开发与编译器面试
小节：GPU 体系结构与 CUDA 基础（Q1–Q30）
知识点：Q1 · SM 内部部件，以及 CUDA Core、Tensor Core、Register File 的分工
上次：无。这是这份 128 题的第一课
下次：H 卡与 B 卡的芯片排布，然后才是 Q2 · Grid、Block、Thread、Warp
PTX：本课停在 SM 框图和容量数字，不进入单条指令
```

## 为什么现在讲这个

后面的 occupancy、bank conflict、WGMMA、roofline 都默认你已经知道一块工作被放到哪个 SM 上、这个 SM 能同时放多少 warp、矩阵乘走哪条流水。Q1 要先把这块硅片的分区、每区的寄存器切片、共享的 smem 池，以及 CUDA Core 和 Tensor Core 各自的吞吐口径分开。题单里有几处把 A100 和 H100 的数字写到了同一句里，面试时按代际报数，否则 occupancy 和峰值算力会对不上。

## 进度

- [x] Q1 · SM 内部部件
- [x] H 卡与 B 卡的芯片排布
- [ ] Q2 · Grid / Block / Thread / Warp
- [ ] Q3–Q30 · 其余 CUDA 基础
- [ ] Q31–Q56 · 手撕 kernel
- [ ] Q57–Q87 · MLIR 与 AI 编译器
- [ ] Q88–Q105 · 昇腾与国产平台
- [ ] Q106–Q115 · 量化与精度
- [ ] Q116–Q128 · 性能分析与工程实践

## 先建立这张图

一个 SM 是一块能独立调度的计算单元。从 Volta 起，数据中心 GPU 的 SM 都切成 4 个处理分区，NVIDIA 图上叫 processing block 或 sub-partition。

每个分区自己有：

- 1 个 warp scheduler
- 1 个 dispatch unit
- 一份 16,384 个 32 位寄存器的切片
- 自己的 FP32 / INT32 / FP64 执行单元
- 自己的 LD/ST 单元和 SFU
- 1 个 Tensor Core

四个分区合起来共享：

- L1 指令缓存，再分给各分区的 L0 指令缓存
- L1 数据缓存和 shared memory 的统一容量池
- 纹理单元
- Hopper 起还有 TMA

一个 warp 被分到某一个分区之后，寄存器就落在那个分区的切片里。四个 scheduler 各自从自己名下已经就绪的 warp 里挑一条指令发射。smem 和 L1 是整颗 SM 的池子，所以 `__syncthreads()` 等的是这个 block 里所有分区上的 warp。

```text
SM
├── 分区 0: scheduler + 16K registers + CUDA cores + 1 Tensor Core + LD/ST + SFU
├── 分区 1: 同上
├── 分区 2: 同上
├── 分区 3: 同上
└── 共享: L1/smem 池、指令缓存、纹理单元
```

## 三个部件各自做什么

CUDA Core 做逐元素的标量运算：加减乘、FMA、整数运算、比较。一条 FP32 FMA 算一次乘加。它处理的是寄存器里的标量，矩阵乘如果拆成 CUDA Core 循环，吞吐会低一个数量级。

Tensor Core 做小矩阵的乘累加。A100 每个分区 1 个第三代 Tensor Core，一颗 SM 共 4 个。第三代每个 Tensor Core 每拍做 256 次 FP16/FP32 FMA，四个合起来每拍 1024 次。这就是白皮书里 312 TFLOPS 的来源，具体换算留给后面的峰值课；这里先记住它是矩阵阵列，输入形状和数据类型是固定的。

Register File 存每个线程的私有上下文：局部变量、地址、累加器。从 Pascal 到 Hopper，每颗 SM 都是 65,536 个 32 位寄存器，合计 256 KB。四个分区各切 16,384 个。每线程最多 255 个寄存器。寄存器不够时，编译器把值溢到 local memory；local memory 的物理位置在显存，延迟按 global 算。

## 面试要报的数字，按代际分开

| 项目 | A100（sm_80） | H100 SXM（sm_90） | B200 |
|---|---:|---:|---:|
| SM 数 | 108 | 132 | 148 个启用 SM，双 die 各 74；每 die 物理 80 |
| FP32 CUDA Core / SM | 64 | 128 | 128 |
| 每分区 FP32 | 16 | 32 | 32 |
| Tensor Core / SM | 4 | 4 | 4 |
| Register File / SM | 65,536 × 32-bit | 同左 | 同左，256 KB |
| L1 + shared 统一池 | 192 KB | 256 KB | 256 KB |
| 可配置 shared memory | 最高 164 KB | 最高 228 KB | 最高 228 KB |
| 单 block 可用 shared | 最高 163 KB | 最高 227 KB | 同 H100 一档 |
| 最大 warp / SM | 64 | 64 | 64 |
| 最大 block / SM | 32 | 32 | 32 |
| 最大 thread / block | 1024 | 1024 | 1024 |

H100 PCIe 是 114 个 SM，报 132 时要带上 SXM。B200 的 148 是启用数；160 是两颗 die 的物理 SM 总数。

题单写“A100 每 SM 128 个 CUDA Core”。108 × 128 = 13,824，和 A100 的 6,912 个 FP32 core 对不上。128 是 H100 和 B200 的每 SM 数字。A100 是 4 × 16 = 64。

题单写“每块含 32 个 FP32 lane、8 个 SFU、16 个 LD-ST”。32 个 FP32 对应 H100 的分区。A100 的 GTC 框图里，每个分区画的是 8 个 LD/ST 和 1 个 SFU。面试先报 CUDA Core 总数和 Tensor Core 个数，LD/ST 与 SFU 的逐分区个数以该代框图为准，不要把两代框图合成一句。

题单写“A100 smem 192KB、H100 228KB”。A100 的 192 KB 是 L1 和 shared 的统一池，shared memory 最高配到 164 KB。H100 的统一池是 256 KB，shared memory 最高 228 KB。CUDA 还为每个 block 保留 1 KB，所以单 block 上限分别是 163 KB 和 227 KB。

## CUDA Core 和 Tensor Core 的吞吐差

A100 白皮书的稠密峰值：

- FP32 CUDA Core：19.5 TFLOPS
- FP16 Tensor Core：312 TFLOPS
- BF16 Tensor Core：312 TFLOPS
- TF32 Tensor Core：156 TFLOPS
- 结构化稀疏打开后，FP16 Tensor Core 到 624 TFLOPS

312 / 19.5 = 16。同一颗 A100 上，FP16 矩阵乘的 Tensor Core 峰值是 FP32 CUDA Core 峰值的 16 倍。报“高一个数量级以上”时，把 19.5 和 312 一起说出来，并注明这是稠密、不含稀疏的 2 倍。

这个比值只说明矩阵乘该走 Tensor Core。RMSNorm、softmax 的 exp、逐元素激活仍然走 CUDA Core 或 SFU，因为它们没有矩阵形状。

## 寄存器如何决定 occupancy

Occupancy 在这里先用最常用的定义：驻留 warp 数 / 该 SM 的最大 warp 数。A100 和 H100 都是 64。

四个上限同时存在，驻留 block 数取最小值：

1. 寄存器：`block 数 × 每 block 线程数 × 每线程寄存器数 ≤ 65536`
2. shared memory：`block 数 × 每 block 的 smem ≤ 该 SM 配给 shared 的容量`
3. warp：`block 数 × 每 block 的 warp 数 ≤ 64`
4. block 个数：不超过 32；线程总数不超过 2048

具体算一笔。A100，block 256 线程，也就是 8 个 warp，每线程 64 个寄存器，每 block 48 KB shared memory。

```text
每 block 寄存器 = 256 × 64 = 16,384
寄存器能放的 block = 65,536 / 16,384 = 4
shared 能放的 block = 164 KB / 48 KB = 3
warp 能放的 block = 64 / 8 = 8
block 个数上限 = 32
线程上限 = 2048 / 256 = 8
```

最小的是 shared memory 的 3。驻留 3 个 block、24 个 warp，occupancy = 24 / 64 = 37.5%。

同一配置把每线程寄存器改成 128：

```text
每 block 寄存器 = 256 × 128 = 32,768
寄存器能放的 block = 65,536 / 32,768 = 2
```

这时寄存器比 shared memory 更紧，驻留 2 个 block、16 个 warp，occupancy = 25%。

H100 的 shared 上限是 228 KB。48 KB 的 block 能放 4 个，64 寄存器时寄存器也只放 4 个，于是驻留 4 个 block、32 个 warp，occupancy = 50%。同一份代码，shared 从 A100 的约束变成和寄存器并列的约束。

可运行脚本：

```bash
python3 operators/code/cuda/sm_occupancy_budget.py
```

预期输出：

```text
A100, 256 threads, 64 regs/thread, 48 KB smem
  warps_per_block: 8
  regs_per_block: 16384
  blocks_by_registers: 4
  blocks_by_shared_memory: 3
  blocks_by_warps: 8
  blocks_by_threads: 8
  blocks_by_blocks: 32
  resident_blocks: 3
  resident_warps: 24
  occupancy_percent: 37.5
  binding: shared_memory

A100, 256 threads, 128 regs/thread, 48 KB smem
  warps_per_block: 8
  regs_per_block: 32768
  blocks_by_registers: 2
  blocks_by_shared_memory: 3
  blocks_by_warps: 8
  blocks_by_threads: 8
  blocks_by_blocks: 32
  resident_blocks: 2
  resident_warps: 16
  occupancy_percent: 25.0
  binding: registers

H100, 256 threads, 64 regs/thread, 48 KB smem
  warps_per_block: 8
  regs_per_block: 16384
  blocks_by_registers: 4
  blocks_by_shared_memory: 4
  blocks_by_warps: 8
  blocks_by_threads: 8
  blocks_by_blocks: 32
  resident_blocks: 4
  resident_warps: 32
  occupancy_percent: 50.0
  binding: registers
```

H100 最后一行的 binding 在并列时取字典里先出现的 `registers`。两个上限都是 4，occupancy 仍是 50%。

这段计算只用到容量除法，在 CPU 上就能复算。它给出的是硬件上限。真实 occupancy 还要看编译器报告的寄存器数，以及驱动是否把 shared carveout 配到了 164 KB 或 228 KB。没有 GPU 时，这一课的校验停在这组除法。

## 答这题的顺序

1. SM 分成 4 个分区；每区有 scheduler、寄存器切片、CUDA Core、LD/ST、SFU 和 1 个 Tensor Core。
2. 分区之间共享 L1/smem 池。
3. CUDA Core 做标量 FMA；Tensor Core 做固定形状的矩阵乘累加；Register File 存线程上下文，用量直接限制能驻留多少 warp。
4. 数字按代际报：A100 是 108 SM、每 SM 64 个 FP32、shared 最高 164 KB；H100 SXM 是 132 SM、每 SM 128 个 FP32、shared 最高 228 KB；B200 是 148 个启用 SM。
5. A100 上 312 对 19.5，差 16 倍。

## 自检

1. A100 一颗 SM 有多少个 FP32 CUDA Core、多少个 Tensor Core？
2. 每 SM 的寄存器文件有多大？四个分区各分到多少？
3. A100 的 192 KB 和 164 KB 分别指什么？
4. block 为 256 线程、每线程 64 寄存器、每 block 48 KB smem 时，A100 的 occupancy 是多少，卡在哪一项？
5. 为什么 312 TFLOPS 不能拿来估计 RMSNorm 的吞吐？

答案：

1. 64 个 FP32 CUDA Core，4 个 Tensor Core。
2. 65,536 个 32 位寄存器，256 KB；每分区 16,384 个。
3. 192 KB 是 L1 与 shared 的统一池；164 KB 是 shared memory 的最高配置。单 block 最多用 163 KB。
4. 驻留 3 个 block、24 个 warp，occupancy 37.5%，卡在 shared memory。
5. 312 TFLOPS 是 FP16 Tensor Core 的矩阵乘峰值。RMSNorm 是逐元素和归约，走 CUDA Core 与 SFU。

## 下一知识点

先补芯片排布：H100 / H200 是单 die GH100，B200 是两颗 die 合成一块 GPU。GPC、TPC、L2 分区和 HBM 的位置见 [22-interview-h-b-chip-floorplan.md](22-interview-h-b-chip-floorplan.md)。

其后才是 Q2：Grid 由 Block 组成，Block 整块放到一颗 SM 上，Block 内再按 32 个线程切成 Warp。下一课把“编程视图”和“硬件调度单位”分开，并算清 32 这个宽度和 128 字节访存的关系。
