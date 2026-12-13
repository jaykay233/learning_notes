# Blackwell 双 die、L2 分区，以及 mbarrier 与 `__syncwarp` 的范围

## 本次讲解位置

```text
本次讲解位置
章节：modern-gpu-programming-for-mlsys
小节：Blackwell 封装结构与同步范围
知识点：die 的含义、B200 双 die 上的 L2 物理分布、mbarrier 的参与范围与 __syncwarp 的区别
上次：CUDA host launch、PDL 与 Dynamic Parallelism
下次：通算融合里 Producer warp 承担通信
PTX：bar.warp.sync、mbarrier.arrive、mbarrier.try_wait
```

## 为什么现在讲这个

B200 在软件里是一块 GPU、一份地址空间。L2 合计约 126 MB，访问延迟却会随数据落在哪一块硅片上变化。先分清 die 是什么，才能解释「双 die L2」指的是物理放置，以及跨 die 访问为什么多一跳。

同步也一样。表里把 Hopper 的 mbarrier 标成 Warp Group 级，容易把它和 `__syncwarp` 看成同一层。两者等待的线程集合、到达与等待是否分开，决定了流水线里谁可以先走、谁必须一起停。

## 一、die 是什么

die 是从晶圆上切下来的一块硅片，也就是一颗独立的芯片裸片。封装可以把多块 die 放在一起，再用片间互联连起来。

B200 使用两块 reticle 尺寸的 die，中间由 NV-HBI（NVIDIA High-Bandwidth Interface）连接，聚合带宽约 10 TB/s。CUDA 把这两块 die 呈现为同一块 GPU：同一地址空间，同一份逻辑 L2。

每块 die 上有自己的 SM、L2 分区、内存控制器和本地 HBM。公开拆解与测量里，B200 合计 148 个 SM，L2 约 126 MB。L2 在物理上按 die 分开存放，每块 die 持有自己的 L2 分区，并挨着这块 die 的内存控制器。

软件看到的仍是一份由硬件保持一致的 L2。某颗 SM 访问落在另一块 die 上的缓存行或数据时，请求经过 NV-HBI，延迟高于访问本 die 的 L2。

```text
        die 0                         die 1
   SM + 本地 L2 分区              SM + 本地 L2 分区
   内存控制器 + 本地 HBM          内存控制器 + 本地 HBM
              \                     /
               \                   /
                NV-HBI 约 10 TB/s
                       |
              CUDA 看到一块 GPU
```

「双 die L2 cache」说的就是这份 L2 的物理放置：容量加在一起约 126 MB，数据按 die 落在对应分区里。

## 二、mbarrier 的 Warp Group 级和 `__syncwarp`

一个 warp 是 32 个线程。一个 warp group 是 4 个 warp，共 128 个线程。Hopper 的 `wgmma` 按 warp group 协同发出。

`__syncwarp(mask)` 同步同一个 warp 里、mask 选中的 lane。参与的 lane 到达后一起继续。到达和等待是同一步。它的范围是一个 warp 内部。

mbarrier 是放在 shared memory 里的异步屏障。初始化时写入期望的到达次数。参与者可以是一组线程，也可以是 TMA 按完成字节数报告的进度，或 `tcgen05.commit` 在 MMA 结束后补上的到达。一个 phase 在到达次数满足、并且登记的事务字节也完成之后结束，随后进入下一 phase。

到达和等待分开：生产者可以先 `arrive`，消费者之后再 `wait` 当前 phase。等待范围由初始化时的到达计数决定。Hopper 的 warp specialization 经常按 warp group 分工，所以这个范围常常覆盖一个 warp group；同一机制也可以覆盖一个 CTA 里被指定的那些线程。

| 机制 | 等待谁 | 到达与等待 | 典型用途 |
|---|---|---|---|
| `__syncwarp` | 同一 warp 内被 mask 选中的 lane，最多 32 个 | 同一步，一起继续 | warp 内读写顺序 |
| `__syncthreads` | 整个 CTA | 同一步 | CTA 级汇合 |
| mbarrier | 初始化时约定的到达者，外加 TMA 字节或 MMA commit | 分开，可跨角色等待某个 phase | 流水线 stage 的满/空交接 |

表里 Ampere 的 `sync_threads` 对应 `__syncthreads`，等待整个 CTA。Hopper 把流水线等待交给 mbarrier，搬运角色和计算 warp group 可以各自推进。

## 三、一个具体对照

假设一个 CTA 里有两个 warp group：

```text
warp group 0：warp 0..3，线程 0..127，负责等待数据并计算
warp group 1：warp 4..7，线程 128..255，其中被选出的线程发起搬运
```

若只用 `__syncwarp`，warp 0 的 32 个 lane 可以在本 warp 内对齐。warp 0 看不到 warp 4 是否已经把数据放进 shared memory。

若 mbarrier 初始化为期望 1 次线程到达，外加这一 stage 的 TMA 字节数：

```text
发起搬运的线程：arrive.expect_tx，登记例如 32768 字节
TMA 硬件：每完成一部分字节，减少 pending transaction
warp group 0：wait 当前 phase，直到到达次数和字节数都完成
phase 完成后翻转，下一轮等待相反的 parity
```

这里等待的是「这一 stage 的数据已经到达」，参与完成条件的是到达计数和字节计数。它覆盖的是这次交接的双方，范围由这次 mbarrier 的约定决定。

## 四、常见误读与现象

| 误读 | 实际后果 |
|---|---|
| 把 die 理解成 SM 或 GPC | 无法解释跨 die 的 L2 延迟差，地址仍是统一的 |
| 认为软件看到两份彼此独立的 L2 | 一致性由硬件维护，程序仍使用同一地址空间 |
| 把 mbarrier 的 Warp Group 级理解成 `__syncwarp` | 会按 32 个 lane 的同步去读 128 线程的角色交接，到达计数对不上 |
| mbarrier 的期望到达次数大于实际到达次数 | `wait` 一直等不到该 phase 完成 |
| phase 完成后仍等待旧 parity | 可能把上一轮完成当成这一轮，或一直等到错误的相位 |

## 自测

1. **die 指什么？**
   答：从晶圆上切下来的一块硅片。B200 的一块 GPU 由两块这样的 die 封装在一起。

2. **B200 的 L2 约 126 MB，双 die 在这里改变的是什么？**
   答：改变的是物理放置。L2 分区分布在两块 die 上，软件仍看到一份统一的 L2。跨 die 访问经过 NV-HBI。

3. **`__syncwarp` 最多同步多少个线程？**
   答：同一个 warp 内最多 32 个 lane。

4. **为什么 mbarrier 可以让计算 warp 等待搬运完成？**
   答：到达和等待分开。搬运侧或 TMA 完成到达条件后，计算侧等待的 phase 才结束。

5. **一个 warp group 有多少线程？**
   答：4 个 warp，共 128 个线程。
