# Engram RDMA Prefetch：下标可提前算，传输与计算重叠

> 可运行：[`toy_engram_prefetch.py`](toy_engram_prefetch.py)
> 查表/gate 基础：[`extensions.md`](extensions.md) §B

## 本次讲解位置

```text
章节：models/deepseek-v4.1-flash
小节：Engram 推理 prefetch
知识点：hash 只依赖 token → 提前 RDMA GET；module0 与 block0 重叠
上次：Mega-mHC
下次：回到整模数据流 / DeepInfer 调度
PTX：不适用
```

## 为什么现在讲这个

196B Engram 表放 host、按需 GET。若等算到 layer 1 / 14 再同步拉表，HBM 省了、气泡来了。关键不变量是：**查表下标只由 token 序列决定**，与 hidden 无关，所以 step 一开始就能发 RDMA；gate 仍用当前 hidden，但 **payload 可以先到**。

## 1. 心智模型

```text
tokens 到达
   │
   ├─ 立刻：算 n-gram hash / 多头 index
   ├─ 立刻：对 module0、module1 发起 host→GPU RDMA GET（FP8 行 + scale）
   │
   ├─ 同时：跑 Transformer block 0
   │         └─ block0 结束 → wait module0（应已 ready）→ gate 注入
   │
   ├─ 继续：blocks 1..13
   └─ layer 14 前 → wait module1 → 注入
```

报告：两模块放在 **layer 1 与 14（0-index）**；module0 的 prefetch 与 **第一个 Transformer block** 重叠。

## 2. 完整代码

[`toy_engram_prefetch.py`](toy_engram_prefetch.py) 用逻辑时钟模拟：

| 事件 | 时钟 |
|---|---|
| prefetch_start ×2 | t=0 |
| block0 计算 | +4 |
| wait module0 | 若 latency≤4 → `prefetch_hit`，无 stall |
| blocks 1..13 | +10 |
| wait module1 | latency=3 时必 hit |

```bash
python3 models/deepseek-v4.1-flash/toy_engram_prefetch.py
```

把 `rdma_latency` 调到 20，会看到 `prefetch_wait stall=...`，对应「重叠盖不住传输」。

## 3. 与训练侧的差别（同一不变量）

| | 训练 §3.1.3 | 推理玩具 |
|---|---|---|
| 何时算 index | microbatch 前整批 | decode step 起始 |
| 传输 | 进程组内 embedding prefetch | host RDMA GET |
| 重叠对象 | 常与 vision encoder 前后向重叠 | 与 Transformer block 计算重叠 |
| 精度 | FP8 存/取 + scale 进 GEMM | 玩具用 fp32 Embedding 代替 |

不变量相同：**index(token) 可离线于 hidden**。

## 4. 数值例子

`rdma_latency=3`，block0=4：

```text
t=0   prefetch_start module=0 ready_at=3
t=0   prefetch_start module=1 ready_at=3
t=0   transformer_block_0 start
t=4   transformer_block_0 end
t=4   prefetch_hit module=0
...
t=14  prefetch_hit module=1
```

`rdma_latency=20` 时，block0 结束仍 ready_at=20 → `stall=16`。

## 5. 常见误读

| 误读 | 实际 |
|---|---|
| Engram 注入不依赖 hidden | **表行**可预取；**gate** 仍看 hidden |
| 两模块必须串行拉 | 都可在 step 初并发 GET |
| stall=0 表示不用 Engram | 表示传输被计算盖住 |

## 6. 自检

1. 为何能在 block0 前发 GET？**hash(index) 只含 token。**
2. module0 与谁重叠？**第一个 Transformer block。**
3. gate 能否一并预取？**不能；gate 输入含当前 hidden。**
