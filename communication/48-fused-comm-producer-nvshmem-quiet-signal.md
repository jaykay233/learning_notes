# 通算融合：Producer 做通信，NVSHMEM 寻址，以及 quiet 与 signal

## 本次讲解位置

```text
本次讲解位置
章节：communication
小节：通信与计算放在同一个 kernel 时的角色分工
知识点：Producer 为什么可以承担通信、NVSHMEM 对本地与远端的寻址、quiet 与 signal 的完成语义
上次：Blackwell 双 die L2，以及 mbarrier 与 __syncwarp 的范围
下次：put、get、quiet 与 signal 的完整例子，见 [50-nvshmem-put-get-quiet-signal-example.md](50-nvshmem-put-get-quiet-signal-example.md)
PTX：无单一指令；完成语义对应 NVSHMEM quiet / signal，以及 DeepEP 的到达标志
```

## 为什么现在讲这个

通算融合通常按四步组织：通信和计算放进同一个 kernel；用 Warp Specialization 拆成 Producer 和 Consumer；用细粒度同步做流水线；用 Persistent Kernel 减少反复启动。

Warp Specialization 的 Producer / Consumer 是角色名。Producer 负责把 Consumer 下一步要用的数据准备好。数据在本卡时，这是本地搬运；数据在另一张 GPU 上时，准备数据就是通信。若不先固定这个角色含义，会以为 Producer 只能做本地 load。

接上 NVSHMEM 之后，本地和远端可以用同一种地址写法。访问路径仍取决于目标内存能否直接 load，以及完成之后数据何时可见。

## 一、Producer 做通信

同一个 kernel 里，warp 按编号进入不同角色。Producer 把数据交到本地缓冲，并通过 mbarrier 通知「这一 stage 可以算了」。Consumer 等待该 stage，读取本地数据，算完后释放 stage。

MegaMoE 的 remote pull 可以按这个角色来读。路由后的 token 还在源 rank 的对称缓冲里。本地 expert GEMM 需要的是拉过来之后、按 expert 排好的行。

```text
Producer warp：通信
  读 slot 的 metadata，得到源 rank、源 token、top-k
  从对端 GPU 拉取 FP8 token chunk
  把对应的 scale 按消费者需要的布局写入本地池
  这一 stage 的字节到齐后，通知 mbarrier

Consumer warp：计算
  等待这个 stage 的 mbarrier
  从本地池取已经排好的 token 和 scale
  做 expert GEMM
  用完后释放 stage，让 Producer 填下一批
```

数据路径：

```text
源 rank 对称缓冲
  FP8 token chunk -> 本地 stage / L1 token pool
  x_sf            -> 本地 scale pool，并保持与 token 行对齐
                         |
                         v
                   Consumer 做 block-scaled GEMM
```

时间上两边重叠：

```text
stage:     0        1        2        3
Producer   拉 0     拉 1     拉 2     拉 3
Consumer            算 0     算 1     算 2
```

Consumer 计算 tile 0 时，Producer 已经在拉 tile 1。通信是 Producer 的工作内容：等远端数据可见，从对端地址取数，放到本地缓冲，再把可计算状态交给计算 warp。

本地 GEMM 里的 Producer 是同一套分工。源地址在本卡 HBM 时，TMA 做的是 GMEM 到 SMEM。源地址换成对端 GPU 时，Producer 发出的是跨卡搬运。

用具体 slot 走一遍。某 expert 的全局计数旧值是 10，本 SM 分到 3 条记录，slot 为 10、11、12。slot 12 的 metadata 若是 `(src_rank=1, src_token=7, src_topk=0)`，Producer 按这份 metadata 去 rank 1 取 token 7 的第 0 个 top-k 分支，再写入本地池中与该 routed token 对应的行。Consumer 之后按本地池行号读取，不再逐行跨卡查找。

## 二、NVSHMEM 下本地和远端如何命名

NVSHMEM 给每个 PE 一块对称堆。同一对象在各 GPU 上的偏移相同。Producer 用「对称地址 + PE 编号」指定数据。目标就是本 GPU 时，PE 编号等于自己。

`nvshmem_ptr(sym, pe)` 在目标 PE 的内存已经映射进本 GPU 地址空间时，返回可直接 load/store 的指针。本卡满足这一条件。同节点且 NVLink 或 P2P 映射成功时，对端也满足。这时 Producer 可以使用普通全局访存；映射成功的远端地址可以作为 TMA 的源。延迟仍分别取决于本卡 HBM 和 NVLink。

目标 PE 没有映射进来时，常见于跨节点，`nvshmem_ptr` 返回空指针。Producer 改走 get 或 put。数据由 NIC 搬运，完成后落在本地缓冲里，计算 warp 再从本地缓冲读取。这条路径需要等待完成，并确认远端写入已经可见。

| 目标 | 寻址 | 访问方式 | 计算侧读取位置 |
|---|---|---|---|
| 本 PE | 对称地址 + 本 PE | 直接 load/store | 本地内存 |
| 同节点且已映射的对端 | 对称地址 + 对端 PE | `nvshmem_ptr` 得到的指针，可 load/store | 该映射地址，或先拉到本地缓冲 |
| 未映射的远端 PE | 对称地址 + 远端 PE | get/put，经 NIC | get 完成后的本地缓冲 |

NVSHMEM 统一的是命名方式。Producer 仍要区分目标是否可直接 load，以及数据走的是本卡 HBM、NVLink，还是 RDMA。

## 三、quiet 与 signal

`quiet` 等待本 PE 自己此前发出的通信完成。Producer 连续发出若干 put 或 get 后调用 quiet，会等到这些操作完成。put 完成表示数据已经到达对端，对端随后可以读取。get 完成表示数据已经回到本地缓冲区，本地随后可以读取。

`signal` 是写给对端看的到达标记。常见做法是 payload 写入对端之后，再更新对端对称内存里的信号变量，例如把计数加一。接收方等待这个信号达到约定值，看到该值就说明对应数据已经可见。

一次 put 带 signal 的顺序：

```text
发送 PE
  写入 payload
  更新对端 signal，例如从 3 加到 4
  若还要复用本地发送缓冲，再 quiet，确认自己发出的传输已经完成

接收 PE
  等待 signal >= 4
  读取 payload
```

若接收方在 signal 变成 4 之前读取，可能看到尚未写完的 payload。若发送方在 quiet 返回之前覆盖本地发送缓冲，尚未被取走的数据可能被改掉。

DeepEP 低延迟路径用对端标志做同类到达通知。dispatch 写 `rdma_recv_count`，编码为 `-n-1`；combine 写 `rdma_recv_flag = 1`。接收 warp 轮询到约定值，表示对应数据已经到达。

## 四、常见误读与现象

| 误读 | 可见现象 |
|---|---|
| Producer 只能搬运本卡数据 | 跨卡 pull 被拆到另一个 kernel，融合流水线对不上 |
| slot 直接当作原始 token 下标 | 取错源 token，expert 输入串位 |
| 只拉 FP8 token，不搬对应 scale | 反量化幅度错误，误差随 token 变化 |
| 未映射的远端地址仍按普通指针 load | 访问失败，或读到无效地址 |
| 看到新的计数就立刻读 payload，缺少 release/acquire 或 signal 顺序 | 偶发读到旧数据 |
| quiet 返回前复用发送缓冲 | 对端收到被覆盖后的内容 |

## 自测

1. **Producer 在通算融合里负责什么？**
   答：把 Consumer 下一步要用的数据准备到本地缓冲，并通知该 stage 可以计算。数据在对端 GPU 上时，这件事就是通信。

2. **slot 12 能否直接当作原始 token 下标？**
   答：不能。slot 是专家池位置，要用 metadata 找回源 rank、源 token 和 top-k。

3. **什么情况下 `nvshmem_ptr` 能返回可直接访问的指针？**
   答：目标 PE 的内存已经映射进本 GPU 地址空间时。本卡满足；同节点 NVLink 或 P2P 映射成功时，对端也满足。

4. **quiet 等待的是谁发出的操作？**
   答：调用 quiet 的这个 PE 自己此前发出的 put、get 等通信。

5. **接收方等到 signal 达到约定值，说明什么？**
   答：与该 signal 对应的 payload 已经对接收方可见，随后可以读取。
