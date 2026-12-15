# DeepEP 序关系：自适应路由（AR）与 flag-before-data

```text
本次讲解位置
章节：communication / DeepEP
小节：AR 下的到达序与 flag 正确性
知识点：同 QP 在 AR 下可乱序；flag-before-data 危害；atomic fence 修复多一跳 RTT；AR 在 packet/path 层拆分
上次：高级算子面试主题（53）；通算融合第一章（52）
下次：把本页合同代回 DeepEP put+flag 与 NVSHMEM Device 路径核对
关联：[45 · 自适应路由与乱序代价](./45-rdma-vs-dpdk-and-routing.md)、[48 · quiet / signal](./48-fused-comm-producer-nvshmem-quiet-signal.md)、[52 · put/fence/flag 面试链](./52-comm-compute-overlap-zhihu-ch1-interview.md)
```

## 为什么现在讲这个

单边通信里「先 put data、再打 flag」的正确性依赖**到达序**：接收端看见 flag 时，data 必须已经可读。无自适应路由时，同一 QP 上的 FIFO 递送常被拿来当作到达序来源。开启 AR 之后，这条假设会断；DeepEP 一类 put+flag 路径要重新说明合同与修复代价。

本节只整理下列已讨论过的机制，不扩展未给出的协议细节。

---

## 1. AR 拆在哪一层

自适应路由（Adaptive Routing）的拆分点在 **packet / path 层**，不在「一条消息在软件里是一次 put」这一层：

```text
软件一次 put / 一条消息
  -> 网卡按 MTU 切成多个 packet
  -> AR 按 packet 选 path（不同包可走不同路径）
  -> 接收端按包重组 / 递送给 QP
```

因此：

- **路径层**：每个 packet 独立选路，用来做负载均衡。
- **包层**：同一条消息的多个 packet、以及同 QP 上先后发出的不同消息，都可能因路径延迟差而**乱序到达**。
- **消息/软件层**：应用仍按 put → flag 的提交顺序发；AR **不保证**接收端按同一顺序看见 payload。

与 [45](./45-rdma-vs-dpdk-and-routing.md) 的关系：45 章写的是「乱序在 go-back-N 下等价丢包」的带宽账；本页写的是「flag 可见 ⇒ data 可读」这条正确性合同在 AR 下是否还成立。

---

## 2. 同 QP 也可能乱序

常见默认心智：

```text
同一 QP = FIFO 提交 + FIFO 到达
  => put(data) 在前、put/atomic(flag) 在后
  => 对端先看到完整 data，再看到 flag
```

AR 开启后：

```text
同一 QP 上先后发出的 data 与 flag
  仍按提交序进入发送侧
  但 data 与 flag 的 packet 可走不同 path
  => 对端可能先看到 flag packet，后看到 data packet
```

结论（要能直接说出口）：**AR 可以让同一 QP 上的包乱序到达。** 「同 QP」不再自动等于「flag 可见则 data 已就绪」。

---

## 3. flag-before-data 危害

协议形状：

```text
发送端：put(data) → 再发 flag（或 atomic 当 flag）
接收端：poll/wait(flag) → 读 data
```

在「同 QP FIFO」假设下，flag 是 data 的完成证明。AR 破坏到达序后，出现：

```text
flag-before-data：
  接收端 flag 已可见
  data 的部分或全部 packet 尚未到达（或尚未对软件可见）
  => 读到的是旧缓冲 / 未写完的槽 / 半包
```

危害类型：

- **正确性**：专家 token、KV 块、scale 等被提前消费 → 静默算错或确定性错位。
- **难查**：Nsight 上通信「看起来完成了」，数值对拍才爆；偶发路径延迟差会表现为间歇性失败。

这就是为什么「只用 atomic add 当 flag、省掉规范 fence」在无 AR / 强 FIFO 硬件行为上可能碰巧正确，在 AR 下不能当规范合同。

---

## 4. 修复：atomic fence，以及多出来的 RTT

为恢复「flag 可见 ⇒ data 可读」，需要在 data 与 flag 之间插入**真正的序**：

```text
put(data)
  -> fence / 等价的按序完成等待（含以 atomic 等原语实现的 fence 语义）
  -> 再发 flag
```

代价：

```text
无 fence：data 与 flag 可在途流水；完成通知几乎贴着最后一拍 data
有 atomic fence：发送端必须等 data 侧完成语义成立后才发 flag
  => 相对「flag 紧跟 data 发出」的路径，多出一截往返等待
  => 账面上常记为额外约 1 个 RTT 量级的延迟（具体数值随链路与实现变）
```

面试表述：

1. 先画 put → flag 合同与 AR 下的反例（flag-before-data）。
2. 再说明修复是补上 fence/序，不是换一个更响的 flag。
3. 最后承认：atomic fence 换正确性，付的是**额外 RTT 量级**的延迟；这是吞吐/延迟与正确性的显式交易。

DeepEP / NVSHMEM 实践里「atomic 当 flag、绕过 `nvshmem_fence()`」属于利用当时硬件递送序的 trick（见 [52](./52-comm-compute-overlap-zhihu-ch1-interview.md)）；AR 打开后，该 trick 与「规范 fence」之间的差距会变成可见的正确性风险，修复成本就是上述 RTT。

---

## 5. 一张对照表

| 假设 / 手段 | 到达序 | flag 合同 | 典型代价 |
|---|---|---|---|
| 同 QP FIFO，无 AR | data 先于 flag 到达 | flag ⇒ data 可读 | 无额外序开销 |
| 同 QP + AR | 同 QP 包可乱序 | flag 可能先到 | flag-before-data 错读 |
| put + atomic flag（无 fence） | 依赖硬件碰巧保序 | 非规范保证 | 快，但 AR 下不安全 |
| put + atomic/规范 fence + flag | 由 fence 重建提交→可见序 | 合同恢复 | **约多 1 RTT** |

---

## 6. 自检

1. AR 的负载均衡发生在哪一层？为什么「一次 put」仍可能乱序？
2. 为什么「同一 QP」在 AR 下不能再当 FIFO 到达的充分条件？
3. 什么是 flag-before-data？接收端会读到什么？
4. 用 atomic fence 修复后，主要多付什么？
5. 本题与 45 章「乱序 = 假丢包」分别优先保护哪类性质？

**参考答**:
1. packet/path 层；一条消息被切成多 packet 后可走不同 path，到达序与提交序可分离。
2. AR 按包选路，同 QP 上先后发出的 data/flag packet 可乱序到达。
3. flag 已可见但 data 未就绪；读到旧数据、半包或未写完槽。
4. 发送端在发 flag 前等待 data 完成语义，延迟上大约多一个 RTT 量级。
5. 45 章保护可靠传输下的有效带宽；本页保护 put+flag 正确性合同。
