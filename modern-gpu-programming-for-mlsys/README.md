# Modern GPU Programming for MLSys 学习笔记

课程：

- <https://github.com/mlc-ai/modern-gpu-programming-for-mlsys>

本目录整理对话中围绕 GPU 数据布局、命名轴、Replication、Offset、
shared memory swizzle、Tensor Core fragment、`ldmatrix`、K 循环
pipeline、TMA 异步搬运和 Roofline 性能分析展开的内容，重点关注这些
概念如何影响推理系统中的 GEMM、Attention 以及 KV Cache 数据路径。

## 文档索引

| 文档 | 内容 |
|---|---|
| [01-data-layout-and-named-axes.md](01-data-layout-and-named-axes.md) | Shape-Stride、Tile Layout、命名轴、Register Fragment |
| [02-replication-and-offset.md](02-replication-and-offset.md) | `R[...]` 副本、`O[...]` 偏移、TMEM 广播、GPU Mesh |
| [03-practice-and-corrections.md](03-practice-and-corrections.md) | 自测题、原始答案、逐题订正 |
| [04-swizzle-layout.md](04-swizzle-layout.md) | shared memory bank conflict、XOR swizzle、完整地址推导 |
| [05-ampere-mma-fragments.md](05-ampere-mma-fragments.md) | `mma.sync`、A/B/C/D fragment、`ldmatrix.x1/x2/x4`、`.trans` |
| [06-warp-tile-and-k-pipeline.md](06-warp-tile-and-k-pipeline.md) | Warp tile、fragment 复用、K 循环、`cp.async`、double buffering |
| [07-hopper-wgmma-and-blackwell-tmem.md](07-hopper-wgmma-and-blackwell-tmem.md) | Hopper WGMMA accumulator fragment、CUTLASS `CLayout`、Blackwell TMEM、`tcgen05`、SFA/SFB 与 `scale_vec` |
| [08-tma-tile-copy-and-synchronization.md](08-tma-tile-copy-and-synchronization.md) | TMA descriptor、128-byte swizzle、3D box、row layout、pipeline、`ldmatrix` 判断、mbarrier load 与 bulk-group store |
| [08-tma-practice-and-solutions.md](08-tma-practice-and-solutions.md) | TMA 10 道自测题、计算推导与答案 |
| [09-tensor-cores-tcgen05.md](09-tensor-cores-tcgen05.md) | Blackwell `tcgen05.mma`、TMEM accumulator、`tcgen05.commit`、`cta_group`，以及 DeepGEMM MegaMoE 的 UTCCP 4×32 SF transpose |
| [10-tmem-allocation-lifecycle.md](10-tmem-allocation-lifecycle.md) | TMEM 容量、按列 allocation、warp Lane 访问窗口、`tcgen05.ld/st`、shape/num、pack/unpack，以及 `wait::ld/st` 的异步完成边界 |
| [11-mbarrier-phase-lifecycle.md](11-mbarrier-phase-lifecycle.md) | `mbarrier` 的 arrival、phase 完成条件、parity 翻转、threads 与 TMA 的 fence / sync 交接、`full` / `empty` stage 所有权，以及 `tcgen05.commit` 的完成 arrival |
| [12-clc-dynamic-scheduling.md](12-clc-dynamic-scheduling.md) | 静态 persistent scheduler 的 launch tail、CLC 请求生命周期、请求与当前 tile 的异步重叠、静态与动态调度的适用边界，以及 `sm_100+` 硬件限制 |
| [13-tirx-first-kernel.md](13-tirx-first-kernel.md) | TIRx 单 tile GEMM 数据路径、`T.device_entry()` 的 device region 语义、Scope / Layout / Dispatch、SMEMPool、TMEM allocation、elected-thread MMA 与 warpgroup writeback |
| [14-tirx-layout-api.md](14-tirx-layout-api.md) | TIRx `TileLayout` 的 `S[...]`、`R[...]`、固定 offset、命名轴语义、`apply()` 的三种入口、TMEM accumulator、scale-factor replica、`tmem_datapath_layout` 的 D/F row mapping、`tcgen05_atom_layout` 的 atom / rep / register mapping、`wg_local_layout` 的 warpgroup row-to-thread mapping，以及 `ComposeLayout` 与 shared-memory XOR swizzle |
| [15-gemm-basics.md](15-gemm-basics.md) | Tiled GEMM 的优化路线、`D = A * B^T` 约定、Blackwell 四段数据路径、单 tile baseline、`hgemm_v1` 完整代码、`D[73,91]` 的 TMEM 与 thread 映射、`hgemm_v2/v3` 的 K-loop 与 Multi-CTA spatial tiling，以及 `accum` 首轮覆写、后续累加、mbarrier phase 协议和 CTA tile 覆盖验证 |
| [16-gemm-async-tma.md](16-gemm-async-tma.md) | `hgemm_v4` 的单线程 TMA Load、`mbarrier.arrive.expect_tx`、32768-byte transaction trace、`try_wait` phase 协议、`fence.proxy_async`、TMA Store `commit_group` / `wait_group(0)` 与完整验证脚本 |
| [17-gemm-software-pipeline.md](17-gemm-software-pipeline.md) | `hgemm_v5` 的 `PIPE_DEPTH=2` 双缓冲、prologue prefetch、stage ring、每 stage 独立 TMA barrier、`phase_tma` / `phase_mma` 翻转规则，以及 `K_TILES=5` 的完整执行 trace |
| [18-gemm-persistent-kernel.md](18-gemm-persistent-kernel.md) | `hgemm_v6` 的 1D persistent CTA grid、`ClusterPersistentScheduler2D`、`work_id` / `init(bx)` / stride 148、M 优先与 N 优先的完整编号对照、`l2_group_size=8` 的 L2 locality、CTA 生命周期内复用 TMEM / SMEM / barriers，以及 barrier phase parity 证明 |
| [19-gemm-warp-specialization.md](19-gemm-warp-specialization.md) | `chapter_gemm_advanced` Step 7 的 `hgemm_v7`、TMA producer / MMA consumer / writeback 三角色拆分、`tma2mma` / `mma2tma` 的 SMEM full-empty 协议、`mma2ld` / `ld2mma` 的 TMEM result-reuse 协议、named barrier、完整代码与 `PIPE_DEPTH=2` 交接 trace |
| [20-gemm-two-cta-cluster.md](20-gemm-two-cta-cluster.md) | `chapter_gemm_advanced` Step 8-9 的 `hgemm_v8` / `hgemm_v9`、Two-CTA cooperative MMA、`cta_mask=3`、跨 CTA TMEM 复用、Multi-Consumer Warp Specialization、共享 staged B、`512 x 256` cluster tile、按 consumer 索引的 TMEM / barriers、`98304`-byte K-stage TMA transaction，以及完整 GPU 与静态验证代码 |
| [21-flash-attention.md](21-flash-attention.md) | `chapter_flash_attention` 的 Q/K/V tile 分解、online softmax、conditional rescaling、`S` / `P` / `O` TMEM 复用、causal mask、GQA packed rows、causal LPT scheduling、L2 swizzle、FP64 reference、`rtol` / `atol` 容差验证、完整数值与调度验证脚本 |
| [22-roofline-and-course-completion.md](22-roofline-and-course-completion.md) | `chapter_performance` 的 arithmetic intensity、B200 ridge point、GEMM / materialized attention / Flash prefill / decode 的瓶颈分类、完整 Roofline 脚本，以及教材正文 Parts I-IV 的课程收束 |
| [23-benchmarking-timing-boundary.md](23-benchmarking-timing-boundary.md) | `appendix/benchmarking_gpu_kernels` 的计时边界、CUDA event 与 synchronized host timer 的差异、完整边界对比脚本和 dry-run 验证 |
| [24-kernel-launch-pdl-and-dynamic-parallelism.md](24-kernel-launch-pdl-and-dynamic-parallelism.md) | CUDA host launch、GPU dispatch、PDL 与 Dynamic Parallelism 的边界、完整 CUDA 示例、同步契约与执行 trace |
| [25-blackwell-dual-die-l2-and-mbarrier-scope.md](25-blackwell-dual-die-l2-and-mbarrier-scope.md) | die 的含义、B200 双 die 上的 L2 物理分布，以及 mbarrier 参与范围与 `__syncwarp` 的区别 |

## 当前进度

已完成：

```text
Shape-Stride 模型
Tile Layout
命名轴 @m / @TLane / @TCol / @laneid / @reg
Register Fragment 映射
Replication R[...]
Offset O[...]
Shared memory bank conflict
XOR swizzle
mma.sync.aligned
m16n8k16 A/B/C/D fragment
ldmatrix x1 / x2 / x4
ldmatrix.trans
Warp tile M/N 分解
A/B fragment 复用
K 循环累加
Double buffering
cp.async pipeline
Hopper WGMMA accumulator fragment
WGMMA M*N/128 register mapping
CUTLASS CLayout shape / stride 推导
Blackwell TMEM accumulator
TLane / TCol 二维地址
tcgen05.mma completion
tcgen05.ld 与 tcgen05.wait::ld
Block-scaled MMA 的 SFA/SFB
SFA/SFB 的 SMEM -> TMEM 数据路径
tcgen05.cp 与 .warpx4 四分区广播
scale_vec::1X / 2X / 4X
TMEM partition、word byte、K-block reuse 三种复制的区别
Ampere / Hopper / Blackwell 三种数据路径的对比
Producer / Consumer layout 契约检查
布局错误与同步错误的区分方法
chapter_layout_generations 完成
TMA 单 thread 提交整个 tile
tensor map descriptor 与单次 copy 参数
TMA 写入 128-byte swizzled layout
3D TMA 搬运多个 swizzle atoms
TMA box 最内层宽度限制
128-byte grouped layout 与 256-byte row stride
TMA load 的 mbarrier completion
arrival count 与 pending transaction bytes
TMA store 的 commit group / wait group
load / store 同步机制差异
full / empty barrier 与 stage 所有权
双 stage pipeline
prologue / steady state / epilogue
pipeline phase 与 stage reuse
TMA 之后是否需要 `ldmatrix` 的判定
`mma.sync`、WGMMA、`tcgen05` 的 operand 消费差异
TMA tensor map descriptor
WGMMA / Tensor Core matrix descriptor
descriptor 布局 ABI
base offset / phase 与 descriptor 一致性
chapter_tma 完成
tcgen05.mma 的单 thread 发起语义
tcgen05.mma 指令字段
TMEM accumulator
tcgen05.commit 与 mbarrier
tcgen05 与 TMA load / store 的同步机制对比
cta_group::1 与 cta_group::2 基本操作范围
cta_group::2 的 CTA pair 资源访问边界
cta_group::1, M=128 的直接 accumulator 映射
cta_group::1, M=64 的 Layout F
cta_group::2, M=256 的 CTA pair accumulator 切分
cta_group::2, M=128 dense A 的 Layout B
block-scaled MMA 的 SFA/SFB 跨 CTA pair 放置
tcgen05 指令之间的 scope / layout / completion 三层契约
UTCCP 4×32 SF transpose：128 个 M/token 行的地址重排
MegaMoE producer 预变换与 consumer UTCCP/TMEM 消费布局的衔接
chapter_tensor_cores 完成（含 DeepGEMM MegaMoE 应用补充）
TMEM 128 Lanes x 512 Columns 与 256 KiB 容量
TMEM 按 Column allocation 与 warp-collective tcgen05.alloc
tmem_addr 的 SMEM 可见性与 allocated_addr 绑定
allocation size 与连续 allocation 单调不增约束
relinquish_alloc_permit 与 tcgen05.dealloc
cta_group::2 的 CTA pair allocation 契约
warpgroup 内四个 warp 的固定 32-Lane TMEM 访问窗口
CTA allocation 边界与 warp Lane 访问限制的区别
tcgen05.ld/st 的 warp-collective 数据通路
shape 与 num 的 data volume / register count 计算
16-bit pack/unpack 语义
tcgen05.ld/st 的异步 issue / completion 边界
tcgen05.wait::ld/st 的 per-thread 完成语义
tcgen05.wait、tcgen05.fence 与跨线程线程同步的区别
chapter_tmem 完成
chapter_async_barriers 的 mbarrier arrival / pending count
mbarrier phase 完成条件
phase 完成后 parity 的 0 / 1 翻转
复用 barrier 时等待当前 round parity
双 stage pipeline 的 stage barrier 与 phase_tma
generic proxy 与 async proxy 的可见性边界
threads 写 SMEM 后通过 fence.proxy.async 交接给 TMA
warpgroup_sync 与 TMA store commit_group / wait_group
full / empty barrier 的 stage 所有权协议
empty barrier 初态与 full / empty 独立 phase
tcgen05.commit 将异步完成事件转换为 mbarrier arrival
chapter_async_barriers 完成
静态 persistent scheduler 的 launch tail
worker 延迟启动与 tile 成本不均衡
CTA launch queue 与软件工作队列的区别
CLC 取消 pending launch 并接管 coordinate 的基本模型
clusterlaunchcontrol.try_cancel.async 的 16-byte response
CLC request 的 mbarrier arrival 与 complete-tx 完成条件
clusterlaunchcontrol.query_cancel 的 is_canceled 与 get_first_ctaid
多个 thread 提交 CLC request 时的 response 与 barrier 计数
CLC response 的 async-proxy 写入与 generic-proxy 读取
generic proxy 与 async proxy 的抽象含义
CLC response 的跨 proxy 读写顺序
mbarrier 完成通知与 proxy fence 的分工
在计算当前 tile 前提交 try_cancel
用当前 tile 计算隐藏 grid scheduler 延迟
先请求、再计算、最后等待的单请求软件流水
CLC 单 outstanding request 的 buffer / barrier 复用约束
静态 scheduler 在稳定、均匀、短 tile 场景中的优势
CLC 在 worker 启动与 tile 成本不确定时的收益
CLC 的 request / barrier / fence / query 额外开销
CLC 的 sm_100+ 硬件与编译目标边界
H100/H200 不支持 CLC，但支持 thread block cluster
把 CLC 封装为动态 tile scheduler，并保持 mainloop 不变
chapter_clc 完成
TIRx 是使用 threads、SMEM、TMEM、barrier 与 Tensor Core 概念的 Python DSL
Scope 决定哪些 threads 执行 tile 操作
Layout 决定逻辑 tile 如何映射到 memory、Lane、register 或 TMEM
Dispatch 决定 tile 操作使用哪条硬件路径
单 tile GEMM 计算 D = A × B^T
A/B 数据路径：GMEM -> SMEM -> tcgen05.mma
D 数据路径：tcgen05.mma -> TMEM -> registers -> GMEM
cta_id / warpgroup_id / warp_id_in_wg / lane_id
SMEMPool 的 alloc / move_base_to / commit
mbarrier.init 与 tcgen05.alloc
TileLayout 将逻辑 tile 映射到 TLane / TCol
Tx.cta.copy、Tx.gemm_async 与 Tx.wg.copy_async
tcgen05.commit 与 mbarrier.try_wait
tid_in_wg 将 output row 映射到 thread
tcgen05.wait.ld 与 TMEM -> register writeback
relinquish_alloc_permit 与 tcgen05.dealloc
chapter_intro_tirx 第一个单 tile GEMM Kernel
chapter_intro_tirx 补充：T.device_entry 标记 device region
tvm.compile、IRModule 与 tir_pipeline="tirx"
LowerTIRx 展开 tile-level primitives
检查 TIRx script 与最终 CUDA source
编译后 Executable 直接接收 PyTorch tensors
用 fp32 PyTorch 参考值验证 fp16 kernel 输出
rtol / atol 逐元素误差判断
编译、执行、数值错误的三层排查
chapter_intro_tirx 完成
TileLayout 可以组合 S[...]、R[...] 与固定 offset
S[...] 描述依赖逻辑索引的基础物理映射
R[...] 枚举与逻辑索引无关的额外物理副本
固定 offset 整体平移所有物理坐标但不增加副本
apply() 只返回 D(x) + O，不枚举 replica
用 (1, 3)、shape [8, 16] 完整追踪 flatten、decompose 与坐标合成
R[2 : 4@warpid] 为示例元素生成 warpid 5 和 9 两个位置
chapter_tirx_layout_api 第一个知识点完成：S[...]、R[...] 与 offset
命名轴 laneid / warpid / m / TLane / TCol 的坐标空间语义
laneid 是 warp 内线程坐标，TLane 是 TMEM 存储 Lane 坐标
m 的单位和含义由 buffer scope 决定
TCol 以 buffer element 为单位，dtype 决定 hardware Col 打包
同一个 axis 的多个贡献相加，不同 axis 的相同数值不能合并
chapter_tirx_layout_api 第二个知识点完成：命名轴
apply() 的 logical + shape、linear、shard coordinate 三种入口
logical shape 决定 flatten，shard extents 决定 decompose
TileLayout 不保存 logical shape，同一个 (1, 3) 在 [8, 16] 与 [16, 8] 下映射不同
单参数 apply(coord) 按 linear coordinate 处理
用三入口等价性分层定位 flatten、decompose 与 stride / axis 错误
chapter_tirx_layout_api 第三个知识点完成：apply() 输入形式
(2, 128, 112) accumulator layout 的两个 128 x 112 TMEM 区域
TLane 承载 128 个逻辑 M rows，TCol 覆盖 [0, 224)
TCol = 112 * a + col，非 2 的幂 extent 112 无需补齐
layout 只描述 TMEM 坐标，不负责 allocation、MMA 或 tcgen05.ld
chapter_tirx_layout_api 第四个知识点完成：TMEM accumulator layout
scale-factor atom 的 R[4 : 32@TLane] 在 TLane 上生成四份副本
副本偏移为 0、32、64、96，q=0 就是 base 本身
同一个 scale factor 位于四个 32-lane TMEM partition 的本地窗口
8-bit logical TCol s 打包到 hardware TCol s//4 和 byte s%4
layout.apply() 只返回 base，layout.replica 描述四份副本
chapter_tirx_layout_api 第五个知识点完成：scale-factor replication
tmem_datapath_layout 根据 datapath 返回 tcgen05.mma 的 TMEM row mapping
datapath=D 使用 rows=128，恒等映射 TLane=row
datapath=F 使用 rows=64，四个 16-row slab 分散到 Lane 0/32/64/96
F 的公式 TLane=32*(row//16)+row%16，不复制逻辑数据
F 只使用 64 条 active Lane，span TLane=112 来自最高 Lane 111
chapter_tirx_layout_api 第六个知识点完成：tmem_datapath_layout D/F
tcgen05_atom_layout 将 TMEM fragment 的搬运形状映射到线程寄存器
instr_shape 是 lane x bits 的 atom，tensor_shape 和 dtype 推导 .xN
16x128b 的 fp32 K=128 与 fp16 K=256 都使用 .x32
fp16 的两个相邻元素打包进一个 32-bit register 的低半和高半
chapter_tirx_layout_api 第七个知识点完成：tcgen05_atom_layout
wg_local_layout 把逻辑 row 映射到 tid_in_wg，把同一行的 columns 映射到局部 m
默认 rows=128 时，完整 warpgroup 的每个 thread 负责一行
warp 0/1/2/3 分别负责 rows 0..31 / 32..63 / 64..95 / 96..127
wg_local_layout(rows=128).shard 与 32x32b fp32 fragment 的 shard 相同
wg_local_layout 不校验 atom、不处理 dtype packing，也不执行 allocation 或 copy
rows=64 时只生成 tid_in_wg 0..63，剩下 64 个线程没有该 layout 的数据坐标
chapter_tirx_layout_api 第八个知识点完成：wg_local_layout
ComposeLayout 将 affine TileLayout 与 XOR swizzle 组合起来
M/B/S 是 bit count，不是 bytes
(8,64) fp16 的 128B swizzle 使用 M=B=S=3
low 不参与 XOR，保证连续 16-byte vector 保持成组
x=m>>M，source=(x>>S)&mask，x2=x^source，addr=(x2<<M)|low
(8,64)、i=5、j=0 的逐位路径为 320 -> 40 -> 5 -> 45 -> 360
同一路径的 bank 从 0 变为 20
j=0 时八行地址为 72*i，bank 为 0,4,8,...,28
无 swizzle 时八行都落 bank 0
chapter_tirx_layout_api 第九个知识点完成：ComposeLayout 与 shared-memory swizzle
chapter_gemm_basics 第 1 个知识点完成：单 Tile Baseline
K-loop 把一个完整 K 拆成多个 BLK_K chunk，并复用同一个 TMEM accumulator
accum=False 让第一个 K tile 覆盖未初始化 TMEM
accum=True 让后续 K tile 把 partial sum 加到已有 TMEM accumulator
tcgen05.commit 关联异步 MMA 完成事件，mbarrier.try_wait 等待指定 phase
phase_mma 每轮翻转，防止旧 phase 完成状态被下一轮误用
chapter_gemm_basics 第 2 个知识点完成：K-Loop 累加与 MMA barrier phase
spatial tiling 使用 M/N 二维 grid，把输出切成多个 CTA-owned tiles
m_st = bx * BLK_M，n_st = by * BLK_N，A/B load 与 writeback 必须一致使用 offset
K-loop 与 spatial tiling 分别切分 K 和 M/N，二者是正交关系
multi-CTA grid 中每个 CTA 仍可用 cta_group=1 独立计算自己的 output tile
chapter_gemm_basics 第 3 个知识点完成：空间 Tiling（Multi-CTA）
TMA 用单线程提交整块 A/B tile，TMA engine 负责实际搬运
mbarrier 同时跟踪 thread arrival 与 TMA pending transaction bytes
arrive.expect_tx(32768) 登记 A/B 两个 16384-byte fp16 tiles
try_wait 必须等待当前 phase，完成后 phase_tma 每轮翻转
Step 4 仍立即等待 TMA，因此还没有真正 overlap Load 与 Compute
chapter_gemm_async 第 4 步完成：TMA Async Load
hgemm_v5 为 A/B 增加 PIPE_DEPTH=2 的 SMEM ring buffer
prologue 预取前两个 stages，main loop 用 stage = k % PIPE_DEPTH 复用 slot
每个 stage 使用独立 tma_bar，phase_tma 在 ring wrap 时翻转
MMA 仍共用一个 tmem accumulator 和 mma_bar，phase_mma 每轮翻转
回填前必须等待 MMA 完成，避免覆盖尚未消费的 operand stage
Step 5 已建立 prefetch 与部分异步重叠，但完整 producer / consumer 分工留到 Step 7
chapter_gemm_async 第 5 步完成：Software Pipeline（PIPE_DEPTH=2）
persistent kernel 用固定数量的 CTA 顺序处理多块 output tile，避免每块 tile 重复初始化资源
bx = T.cta_id([SM_COUNT]) 将二维 launch grid 改成一维 persistent worker grid
ClusterPersistentScheduler2D 决定 linear_idx、m_idx、n_idx 和 next_tile 的顺序
l2_group_size=8 让 M 方向连续 8 行 tile 共享相同的 N column 编号区间
K_TILES=64、PIPE_DEPTH=2 时每块 tile 的 TMA / MMA completion 次数都是偶数，phase 可在 tile 边界重置为 0
chapter_gemm_async 第 6 步完成：Persistent Kernel + Tile Scheduler
Warp specialization 将 TMA producer、MMA consumer 与 writeback 分成固定角色
WG1 warp 3 只负责 TMA producer，WG1 warp 0 只负责 MMA consumer
WG0 的 128 个 threads 共同完成 TMEM -> RF -> Dsmem -> GMEM writeback
tma2mma 表示 SMEM data 已准备好
mma2tma 表示 MMA 已读完 SMEM stage，可以复用
mma2ld 表示完整 TMEM accumulator 已准备好
ld2mma 表示 writeback 已读完 TMEM，可以供下一块 tile 复用
tma2mma.init(1) 与 32768-byte A/B transaction
ld2mma.init(128) 对应整个 writeback warpgroup
producer 初始 phase=1，consumer 与 writeback 初始 phase=0
PIPE_DEPTH=2 时 MMA(k0) 通过 mma2tma[0] 释放 stage 0 给 TMA(k2)
warpgroup_sync(10) lower 为 bar.sync 10, 128，而不是 cta_sync
TMA store 使用 commit_group / wait_group(0) 与第二次 warpgroup_sync 保护 Dsmem
chapter_gemm_advanced 第 7 步完成：Warp Specialization
Two-CTA cluster 以 256 x 256 output tile 为调度单位
CTA0 加载 A rows 0:128 与 stored-B rows 0:128，CTA1 加载 A/B rows 128:256
cooperative MMA 跨 CTA 读取 SMEM，并产生四个 128 x 128象限
CTA0 的 tma2mma 集中登记两个 CTA 的 65536-byte K-stage transaction
cta_group=2 的 MMA completion 使用 cta_mask=3 通知两侧 CTA
两个 writeback warpgroup 共 256 个 arrivals 才能释放 TMEM
chapter_gemm_advanced 第 8 步第 1 个知识点完成：Two-CTA Tile Ownership
m_st 同时决定 A load rows 与 D store rows
n_st 只决定当前 CTA 提供的 stored-B rows
n_st_epi 决定 D store columns，且不包含 cbx
epilogue 将 128 x 256 TMEM accumulator 分成两个 128-column chunks
两段 TMA store 复用同一份 128 x 128 register fragment 与 Dsmem
chapter_gemm_advanced 第 8 步第 2 个知识点完成：Tile Address 与 Epilogue
CTA0 的 tma2mma barrier 作为两个 CTA 的集中 completion point
tma2mma.init(1) 统计一次软件 arrival，不统计 CTA 或 TMA engine 数量
两个 CTA 的 A/B TMA completion 都通过 remote_view(0) 报告到 CTA0
每个 K stage 的 tx_count 是 2 * (128*64 + 128*64) * 2 = 65536 bytes
只有 CTA0 的 producer lane 执行 arrive(stage, 65536)
只有 CTA0 的 MMA consumer 等待 tma2mma[stage]
chapter_gemm_advanced 第 8 步第 3 个知识点完成：CTA0 集中式 tma2mma barrier
cta_group=2 的 cooperative MMA 读取 CTA pair 的 SMEM 并更新两侧 TMEM
cta_mask=3 将一次 MMA completion multicast 到两个 CTA 的 barrier
TMEM allocation、MMA、commit、deallocation 必须使用一致的 cta_group
两个 writeback warpgroup 共 256 个 arrivals，才能释放跨 CTA TMEM
chapter_gemm_advanced 第 8 步第 4 个知识点完成：Cooperative MMA 与 Completion
ld2mma 从 CTA0 的集中式 fan-in 收集 CTA0 与 CTA1 的 writeback arrivals
每侧 128 个 writer，CTA pair 合计 256 arrivals，phase 才翻转
chapter_gemm_advanced 第 8 步第 5 个知识点完成：跨 CTA TMEM 复用
NUM_CONSUMER=2 将 cluster output tile 从 256 x 256 扩展为 512 x 256
Asmem 增加 consumer 轴，Bsmem 保持单份并被两个 consumers 共享
mma2tma 每个 stage 等待 NUM_CONSUMER 个 MMA-read completion
mma2ld / ld2mma 按 consumer 索引，分别保护 TMEM [0:256] 与 [256:512]
每个 Stage 的 TMA transaction 从 65536 增至 98304 bytes，新增部分是两份 A block
EPI_N=64 让每个 writeback warpgroup 用四轮写回 256 columns
WG0 / WG1 分别使用 named barrier 10 / 11 隔离 Dsmem 生命周期
chapter_gemm_advanced 第 9 步完成：Multi-Consumer Warp Specialization
chapter_gemm_advanced 完成
chapter_flash_attention 第 1 个知识点完成：Tile 分解与 online softmax 三状态
标准 attention 的完整 S/P 为 [L, L]，fp32 下每个 head 占 4L^2 bytes
FlashAttention 按 Q block 固定 query rows，流式读取 K/V blocks
BLOCK_M 是 query rows，BLOCK_N 是 key/value positions
当前 score tile S_block 的 shape 是 [BLOCK_M, BLOCK_N]
row_max 是当前指数参考值，初始必须为 -inf
row_sum 是已处理 positions 的指数和
O 是已处理 positions 的指数加权 V
新参考值 new_max = max(row_max, tile_max)
参考值变化时 alpha = exp(row_max - new_max)
row_sum 与 O 必须使用同一个 alpha 缩放到新尺度
最终输出 O / row_sum
完整 CPU 示例与标准 attention 的 max error 为 6.661338147750939e-16
chapter_flash_attention 第 2 个知识点完成：Conditional rescaling、delta 与 acc_scale
candidate_max = max(row_max, rowmax(S))
delta = (row_max_old - candidate_max) * scale_log2，且 delta <= 0
delta >= -8 时保留旧参考值，acc_scale = 1
delta < -8 时切换到 candidate_max，acc_scale = exp2(delta)
阈值 8 表示新旧 base-2 尺度最多相差 2^8 = 256 倍
row_sum 在 softmax registers 中使用同一个 acc_scale 更新
O 在 TMEM 中由 WG2 按需读入 registers，乘 acc_scale 后写回
WG2 先按 row 生成 should_rescale，再用 any_sync 汇总每个 warp 的 32 行
如果整个 warp 的 32 行都 acc_scale = 1，则跳过 TMEM -> registers -> TMEM 数据操作
即使跳过数据操作，也必须完成 p_o_rescale 与 softmax_corr.empty 的 barrier arrivals
完整 CPU 示例验证 delta = -3 走 keep 快路径，delta = -9 走 switch 慢路径
chapter_flash_attention 第 3 个知识点完成：S / P / O 的 TMEM layout 与分时复用
S0、S1、O0、O1 各占 128 个 fp32 physical columns，合计刚好 512 columns
tmem_as_f16 的 1024 个 fp16 logical slots 是同一块 TMEM bits 的另一种索引
每个 32-bit physical column 包含两个 fp16 slots，slot s 对应 column s // 2 与 half s % 2
P0 占用 [64, 128)，覆盖 S0 的后半部分
P1 占用 [192, 256)，覆盖 S1 的后半部分
P 与 S 是分时复用，不是同时保存
softmax 必须先把完整 S 读入 registers，P 才能覆盖 S 的后半部分
PV MMA 消费完 P 之前，下一轮 QK^T MMA 不能重新覆盖同一区域
s_ready、tcgen05.wait::st、p_o_rescale 与 p_ready_2 共同保护 S/P 的生命周期
完整 Python 地址计算脚本验证 P0/P1 的 physical column、fp16 half 与 overlap 范围
chapter_flash_attention 第 4 个知识点完成：QK^T、softmax、PV 数据路径
QK^T MMA 从 SMEM 读取 Q/K，把 S 写入 TMEM
softmax 将 S 读入 registers，再把 P 写回 TMEM
PV MMA 使用 TMEM 中的 P 与 SMEM 中的 V 更新 O
chapter_flash_attention 第 5 个知识点完成：Warp 角色、register 与 barrier 分工
chapter_flash_attention 第 6 个知识点完成：Q/K/V pipeline 时间线
chapter_flash_attention 第 7 个知识点完成：Correction、最终归一化与 epilogue
chapter_flash_attention 第 8.1 个知识点完成：Causal mask
block-level 跳过与对角线块内的逐行列屏蔽分开处理
同一 sequence 下不同 GQA query heads 共享 causal 边界
chapter_flash_attention 第 8.2 个知识点完成：GQA packed Q rows 与 K/V 复用
packed row 还原公式为 sequence = row // GQA_RATIO、head_offset = row % GQA_RATIO
逐 query head 仍满足 S_h = Q_h @ K_g^T、O_h = softmax(S_h) @ V_g
GQA 不增加 Q heads 或参数，只减少 K/V heads、KV cache 与 K/V 流量
chapter_flash_attention 第 8.3 个知识点完成：Causal LPT scheduling 与 L2 swizzle
causal task 成本随 m_block 增大而阶梯上升
task index 先按 l2_swizzle 分组，再反转 m_block 顺序
示例配置下 LPT 最大 worker load 为 40，natural order 为 44
causal path 每个 CTA 只处理一个 task，next_tile 直接结束 loop
chapter_flash_attention 第 8.4 个知识点完成：Reference 与容差验证
FP64 reference 是数学 oracle，生产 reference 是序列和 API 语义 oracle
GQA reference 通过 repeat_interleave 将 K/V heads 展开到 Q heads
非方阵 causal mask 使用 k <= q + (SEQ_LEN_KV - SEQ_LEN_Q)
assert_close 的逐元素条件是 abs_error <= atol + rtol * abs(expected)
fp16 输入、fp32 累加、fp16 P、fp16 输出的实测 max_abs_error 为 1.7804e-4
mask、scale、head layout 三类注入错误分别产生不同量级的 tolerance failure
chapter_performance：arithmetic intensity 与 B200 ridge point
FLOP / byte 必须对应明确的 HBM、L2 或 SMEM memory level
B200 近似 ridge point 为 2000 / 8 = 250 FLOP/byte
方阵 GEMM N=4096 的理想 HBM AI 为 1365.33 FLOP/byte
单个 128x128x64 fp16 CTA stage 的局部 HBM AI 为 64 FLOP/byte
materialized attention 在 S=4096、D=128 时 AI 为 62.06 FLOP/byte
Flash Attention prefill 在同一配置下 AI 为 2048 FLOP/byte
decode 一个 token、KV length 4096 时 AI 约为 1 FLOP/byte
prefill 通常 compute-bound，单 token decode 通常 memory-bound
memory-bound 优先减少 byte，compute-bound 优先减少 Tensor Core 等待
完整可运行脚本 modern-gpu-programming-for-mlsys/code/roofline_capstone.py
chapter_performance 完成
教材正文 Parts I-IV 主线收束完成
appendix/benchmarking_gpu_kernels 第 1 个知识点完成：Define the Timing Boundary
CUDA event 测 GPU-stream interval，synchronized host timer 测单次调用端到端延迟
event 区间包含期间的所有 stream work 与 idle gap，不等于 kernel duration 之和
GEMM-only、GEMM+ReLU event 和 GEMM+ReLU host call 是三种不同边界
FLOP 分子必须和计时分母描述同一个 operation
完整边界对比脚本 modern-gpu-programming-for-mlsys/code/benchmark_timing_boundary.py
[x] CUDA 执行机制补充：PDL 与 Dynamic Parallelism 的 launch / synchronization 边界
CUDA 执行机制补充：区分框架 operator dispatch、host launch、GPU dispatch 与 kernel execution
PDL 在同一 stream 中通过 programmatic trigger 和 dependency wait 暴露启动重叠机会
PDL 可重叠 GPU 侧 secondary launch latency，不会消除 host API 提交成本
Dynamic Parallelism 由 GPU parent kernel 发起 child grid，任务配置可由 device 数据决定
PDL 与 Dynamic Parallelism 的发起者、依赖语义、同步边界和适用场景
完整 CUDA 示例 modern-gpu-programming-for-mlsys/24-kernel-launch-pdl-and-dynamic-parallelism.md
```

## 下一知识点

```text
chapter_tirx_layout_api 完成
-> chapter_gemm_basics 第 1 步完成
-> chapter_gemm_basics 第 2 步完成：K-Loop 累加与 MMA barrier phase
-> chapter_gemm_basics 第 3 步完成：空间 Tiling（Multi-CTA）
-> chapter_gemm_async 第 4 步完成：TMA Async Load
-> chapter_gemm_async 第 5 步完成：Software Pipeline（PIPE_DEPTH=2）
-> chapter_gemm_async 第 6 步完成：Persistent Kernel + Tile Scheduler
-> chapter_gemm_advanced 第 7 步完成：Warp Specialization 与四条 barrier 交接
-> chapter_gemm_advanced 第 8 步第 1 个知识点完成：Two-CTA Tile Ownership
-> chapter_gemm_advanced 第 8 步第 2 个知识点完成：Tile Address 与 Epilogue
-> chapter_gemm_advanced 第 8 步第 3 个知识点完成：CTA0 集中式 tma2mma barrier
-> chapter_gemm_advanced 第 8 步第 4 个知识点完成：cooperative MMA 与 cta_mask=3 completion
-> chapter_gemm_advanced 第 8 步第 5 个知识点完成：跨 CTA TMEM 复用
-> chapter_gemm_advanced 第 9 步完成：Multi-Consumer Warp Specialization
-> chapter_flash_attention 第 1 个知识点完成：Tile 分解与 online softmax 三状态
-> chapter_flash_attention 第 2 个知识点完成：Conditional rescaling、delta 与 acc_scale
-> chapter_flash_attention 第 3 个知识点完成：S / P / O 的 TMEM layout 与分时复用
-> chapter_flash_attention 第 4 个知识点完成：QK^T、softmax、PV 数据路径
-> chapter_flash_attention 第 5 个知识点完成：Warp 角色、register 与 barrier 分工
-> chapter_flash_attention 第 6 个知识点完成：Q/K/V pipeline 时间线
-> chapter_flash_attention 第 7 个知识点完成：Correction、最终归一化与 epilogue
-> chapter_flash_attention 第 8.1 个知识点完成：Causal mask
-> chapter_flash_attention 第 8.2 个知识点完成：GQA packed Q rows 与 K/V 复用
-> chapter_flash_attention 第 8.3 个知识点完成：Causal LPT scheduling 与 L2 swizzle
-> chapter_flash_attention 第 8.4 个知识点完成：Reference 与容差验证
-> chapter_flash_attention 完成
-> chapter_performance 完成：Roofline 与瓶颈分类
-> 教材正文 Parts I-IV 收束
-> appendix/benchmarking_gpu_kernels 第 1 个知识点完成：Define the Timing Boundary
-> CUDA 执行机制补充完成：PDL 与 Dynamic Parallelism 的 launch / synchronization 边界
-> appendix/benchmarking_gpu_kernels 下一知识点：warm-up、repeat、rounds 与样本稳定性
```

## 核心主线

GPU layout 不只回答“数据在哪个地址”，还要回答：

```text
数据属于哪个 thread / lane
数据位于哪个 register fragment slot
数据位于哪个 TMEM lane 和 column
同一逻辑数据是否需要复制到多个物理位置
是否需要给整体布局增加固定偏移
```

Tensor Core kernel 出错时，计算表达式本身往往没有问题，问题更常出现在：

```text
元素放错 lane
元素占用错误的 register slot
TMEM lane / column 不匹配
共享内存 swizzle 与 descriptor 不一致
生产者写出的 layout 与消费者读取的 layout 不一致
```

## 环境说明

- 当前机器：Apple M5 Pro
- 本机没有 CUDA / Blackwell 硬件
- Blackwell 的 TMEM、`tcgen05`、WGMMA 和 TMA 示例主要用于理解 layout 和代码路径
- 概念学习与静态代码分析可以在 macOS 上完成，实际性能测量需要 NVIDIA GPU

## 后续学习方式

```text
在真实 GPU 上做 microbenchmark
记录 DRAM bytes、Tensor Core busy、SM busy 与主要 stall reason
对 prefill 和 decode 分别建立性能模型
按 appendix 的 benchmarking / debugging 指南做 profiling
把 kernel 接入实际推理框架并测量端到端延迟与吞吐
```
