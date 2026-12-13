# Green Context 的 SM 划分，以及通信 kernel 的驻留范围

## 本次讲解位置

```text
本次讲解位置
章节：communication
小节：通信 kernel 的 SM 分配与驻留
知识点：Green Context、SplitByCount 的最小分区与对齐、Cooperative Launch、单次通信窗口内的 persistent、clusterDim=2 与同一 GPC
上次：Producer 通信、NVSHMEM 寻址、quiet 与 signal
下次：把这些约束代回具体 launch 配置核对 SM 数
PTX：无；主机侧约束决定哪些 SM 同时运行哪些 block
```

## 为什么现在讲这个

通信 kernel 要和计算重叠时，通信侧只能占用一部分 SM，并且发送 block 与接收 block 必须同时在跑。真正决定每组能分到多少 SM 的，是 Green Context 的划分规则。决定这些 block 能否一起等待的，是 cooperative launch、cluster 的同 GPC 约束，以及 kernel 何时释放 SM。

## 一、Green Context 是什么

Green Context 是 CUDA 里的轻量执行上下文。创建时绑定一组固定的 GPU 资源，目前主要是 SM 和 work queue。之后提交到该 Green Context 所属 stream 上的 kernel，只能使用创建时分给它的那些 SM。

普通 context 里，kernel 能用多少 SM 主要由启动配置和当时占用决定。两个 stream 上的 kernel 会争用同一批 SM。Green Context 把 SM 静态划开。分给它的是固定的那些 SM，grid 再大也只在这些 SM 上运行。kernel 代码可以保持不变，主机侧创建 Green Context，并在其中创建 stream。

创建顺序：

```text
查询设备上可用的 SM 资源
  -> 用 cuDevSmResourceSplitByCount 或 cuDevSmResourceSplit 切成若干组
  -> 把分到的资源做成 descriptor
  -> 用 descriptor 创建 Green Context
  -> 在该 Context 里创建 stream
  -> 把 kernel 发到这些 stream 上
```

`cuDevSmResourceSplitByCount` 在默认 `useFlags=0` 时，按最小分区大小和对齐粒度调整请求值。每组实际 SM 数大于或等于 `minCount`，并满足对齐。组数可能少于请求值。

| 架构 | 最小分区 | 对齐 |
|---|---|---|
| Compute Capability 7.x | 2 个 SM | 2 的倍数 |
| Compute Capability 8.x | 4 个 SM | 2 的倍数 |
| Compute Capability 9.0 及以上 | 8 个 SM | 8 的倍数 |

权威数值以查询到的 `minSmPartitionSize` 和 `smCoscheduledAlignment` 为准。`CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING` 会放宽对齐，分区可以更细，同时放弃部分共同调度能力，例如 Hopper 上较大的 thread block cluster。

工程上说的整数倍，指切分后每组 SM 数要满足这些最小分区和对齐约束。

### 划分计算

默认规则下，实际每组 SM 数可以按下面步骤得到：

```text
n = max(minCount, minSmPartitionSize)
n = 向上取整到 smCoscheduledAlignment 的倍数
```

Hopper、GH200、132 个 SM、`useFlags=0` 时，最小分区为 8，对齐为 8。

请求 6 组、每组至少 11 个 SM：

```text
n = max(11, 8) = 11
11 向上对齐到 8 的倍数 = 16
6 * 16 = 96
剩余 SM = 132 - 96 = 36
结果：6 组，每组 16 个 SM，剩余 36
```

请求 2 组、每组至少 1 个 SM：

```text
n = max(1, 8) = 8
2 * 8 = 16
剩余 SM = 132 - 16 = 116
结果：2 组，每组 8 个 SM，剩余 116
```

请求 2 组、每组至少 72 个 SM：

```text
n = 72，已经是 8 的倍数
2 * 72 = 144，超过 132
结果：1 组，72 个 SM，剩余 60
```

下面这段脚本按同一规则复算这三组请求。它验证的是划分算术，不调用 GPU。

```python
#!/usr/bin/env python3

def align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def split_by_count(total, nb_groups, min_count, min_part, align):
    n = align_up(max(min_count, min_part), align)
    actual = min(nb_groups, total // n)
    remaining = total - actual * n
    return actual, n, remaining


cases = [
    (6, 11, (6, 16, 36)),
    (2, 1, (2, 8, 116)),
    (2, 72, (1, 72, 60)),
]

for nb_groups, min_count, expected in cases:
    got = split_by_count(132, nb_groups, min_count, 8, 8)
    print(nb_groups, min_count, got)
    assert got == expected

print("PASS")
```

预期输出：

```text
6 11 (6, 16, 36)
2 1 (2, 8, 116)
2 72 (1, 72, 60)
PASS
```

## 二、通信 kernel 如何占用 SM

DeepEP 机内 dispatch 的 SM90 启动配置与下面这组机制一致：grid 大小为 `num_sms`，默认 20；cooperative launch；`num_sms` 为偶数时 `clusterDim.x = 2`。

### Cooperative Launch

Cooperative launch 要求这次 grid 里的 block 同时拿到 SM。普通启动可以先运行一部分 block，等它们结束后再调度后面的 block。

dispatch 里发送 block 和接收 block 互相等待。发送方等接收方释放环形队列空位，接收方等发送方写入数据和 tail。接收 block 尚未被调度时，已经在运行的发送 block 会一直等待。Cooperative launch 让这大约 20 个 block 一起驻留。放不下时启动失败。

`__launch_bounds__(768, 1)` 使一个 SM 同时驻留一个这样的 block。20 个 block 对应约占 20 个 SM。其余 SM 可以留给同时运行的计算 kernel。

### 单次通信窗口内的 persistent

block 拿到 SM 后，在这一次通信期间留在该 SM 上。等待对端 head、tail 或到达标志时，它循环轮询，期间不退出，也不把 SM 让给别的 block。

这一阶段的数据搬完、同步完成之后，kernel 结束，SM 释放。一次 dispatch 会拆成两到三个先后执行的 kernel，例如先做 layout 或 notify，再做数据搬运。每个 kernel 只在自己这一段占用 SM。后面的计算 kernel 重新申请 SM。

经典 Persistent Kernel 启动一次后继续占着 SM，kernel 不结束。后续 iteration 或后续任务由仍在运行的 block 接着领取，驻留范围可以覆盖更长的工作过程。

两者在等待期间都不退出。差别是驻留何时结束：通信窗口内的 persistent 停在当前 kernel 阶段结束时；经典 Persistent Kernel 可以一直留到更长的工作范围结束。

### clusterDim=2 与同一 GPC

`clusterDim=2` 把 grid 里的 block 两两组成一个 thread block cluster。同一个 cluster 里的 block 同时运行，并落在同一个 GPC 上。GPC 是 GPU 里的一组 SM。被配成一对的两个 block，需要同一 GPC 里的两颗 SM 同时可用。

dispatch 里偶数 block 负责发送，奇数 block 负责接收。`num_sms = 20` 时，cluster 划分为：

```text
cluster 0: block 0 发送 channel 0，block 1 接收 channel 0
cluster 1: block 2 发送 channel 1，block 3 接收 channel 1
...
cluster 9: block 18 发送 channel 9，block 19 接收 channel 9
```

共 10 个 cluster，每个 cluster 的两个 block 在同一 GPC 上一起运行。`num_sms` 为奇数时，启动配置把 `clusterDim.x` 设为 1，不再按两两成组。

Green Context 在 9.0 及以上默认按 8 个 SM 对齐，与共同调度有关。cluster 需要同一 GPC 上的 SM 对，划分结果要能提供这样的 SM 组合。

## 三、常见误读与现象

| 误读 | 可见现象 |
|---|---|
| 请求 11 个 SM，默认就会分到 11 个 | Hopper 上实际每组变成 16，剩余 SM 数与按 11 计算的结果不同 |
| 通信 block 可以等同伴稍后再被调度 | 同伴未驻留时，轮询等待无法结束 |
| 把通信窗口内的 persistent 理解成训练全程驻留 | 当前 kernel 结束后 SM 仍被算作占用，后续 kernel 的重叠关系读错 |
| `clusterDim=2` 只要求两个 block 都在 GPU 上，不要求同一 GPC | cluster 无法按硬件约束放置，启动或共同调度失败 |
| 把剩余分区当成与正式分组相同的性能保证 | 剩余 SM 的共同调度保证较弱 |

## 自测

1. **Green Context 限制的是什么？**
   答：提交到它所属 stream 上的 kernel，只能使用创建时分给它的那些 SM。

2. **Hopper 默认规则下，请求每组至少 11 个 SM，实际每组是多少？**
   答：16。先满足至少 11，再向上对齐到 8 的倍数。

3. **为什么 dispatch 需要 cooperative launch？**
   答：发送 block 和接收 block 互相轮询等待，必须同时驻留。缺少同伴时，已经运行的 block 会一直等下去。

4. **通信窗口内的 persistent 在什么时候释放 SM？**
   答：当前这个通信 kernel 的阶段结束后，kernel 返回，SM 释放。

5. **`num_sms = 20` 且 `clusterDim.x = 2` 时有多少个 cluster？**
   答：10 个。每个 cluster 含一个发送 block 和一个接收 block，两者在同一 GPC 上运行。
