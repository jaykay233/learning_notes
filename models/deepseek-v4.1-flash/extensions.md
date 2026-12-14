# DeepSeek-V4.1-Flash 扩展：视觉 / Engram / DSpark / FP4 / 层级 Indexer

> 可运行代码：[`toy_extensions.py`](toy_extensions.py)
> 主干玩具：[`toy_v41_flash.py`](toy_v41_flash.py) · 总览：[`architecture.md`](architecture.md)

```bash
python3 models/deepseek-v4.1-flash/toy_extensions.py
```

预期末行：`all extension self-checks OK`。

---

## A. 视觉塔与 token 插入

### 本次讲解位置

```text
章节：models/deepseek-v4.1-flash
小节：视觉塔与 token 插入
知识点：patch embed → pixel-unshuffle → MLP → 写入 image 占位
上次：CED + CSA2 文本主干
下次：Engram 条件记忆
PTX：不适用
```

### 为什么现在讲这个

V4.1-Flash 从预训练起就是多模态：图像不是后挂适配器，而是变成与文本同一 hidden 维的 token，再进 CED/CSA2。若跳过这条路径，后面讨论的「modality-specific MoE load balance」没有输入形态可指。

### 机制

报告：ViT（32 层 / d=1024 / 16 heads / patch=14）→ **3×3 pixel-unshuffle**（空间↓、通道↑）→ 2 层 MLP 投到语言 `d=5120` → 插入 image-token 位置。

玩具（`ToyVisionTower`）：

| 步骤 | 真实 | 玩具 |
|---|---|---|
| patch | 14 | Conv stride 4 |
| unshuffle | 3×3 | 2×2 |
| 投影 | MLP → 5120 | 两层 Linear → 64 |

数值例子：`image 16×16`，patch=4 → 特征图 4×4；unshuffle=2 → **2×2=4** 个视觉 token，写入文本序列位置 `[2,3,4,5]`。

### 自检

1. unshuffle 改变的是什么？**空间分辨率下降、通道维上升，总信息按块重排。**
2. 视觉 token 何时进入语言模型？**与文本 embedding 拼进同一序列后，从 encoder 第 0 层起共同前向。**

---

## B. Engram 条件记忆

### 本次讲解位置

```text
章节：models/deepseek-v4.1-flash
小节：Engram
知识点：N-gram 多头 hash 查表 + context-aware gate 注入
上次：视觉 token 进入 hidden
下次：DSpark 投机解码
PTX：不适用
```

### 为什么现在讲这个

Engram 把「背过的局部模式」从主干算力里拆出去：查表便宜、可 host 常驻 + prefetch。196B Engram 参数不进每 token 的 8B/16B 激活账；不懂查表与 gate，会把 552B+196B 和激活参混成一笔。

### 机制

报告：orders `{2,3,4}`，8 hash heads，每 order 总维 2048，每 head 表约 16M（互质表长）；放在 layer 1 与 14；推理侧可 RDMA prefetch；V4.1 **去掉** short causal conv。

玩具（`ToyEngram`）：

```text
token_ids
  → ngram_hashes(order∈{2,3}, heads=2, table=64)
  → Embedding 查表 → concat
  → gate = σ(Linear([hidden; mem]))
  → hidden' = hidden + gate * Value(mem)
```

位置 `t` 的 2-gram 使用 `ids[t-1], ids[t]`（左端 pad 0）。gate 依赖当前 hidden，因此同一 n-gram 在不同上下文写入强度不同。

### 自检

1. Engram 参数为何不算进「每 token 激活 16B」？**查表是条件访问；未命中的行不参与该 token 的矩阵乘激活。**
2. 多 head hash 的作用？**降低单表碰撞；不同 head 用不同 hash，拼接后再投影。**

---

## C. DSpark 投机解码

### 本次讲解位置

```text
章节：models/deepseek-v4.1-flash
小节：DSpark
知识点：并行 draft、prefix survival、按吞吐选验证长度
上次：Engram
下次：FP4 KV
PTX：不适用
```

### 为什么现在讲这个

骨干预训练**没有** MTP；解码加速靠后训的 DSpark。验证长度不是固定 draft_len，而是用置信度估 prefix 存活，再乘 profiled 吞吐曲线取 argmax——这直接决定「多验一个 token 是否划算」。

### 机制

报告：3 个 SWA=128 的 draft block；一次前向出 5 个 draft 位；Markov head 建模 draft 间依赖；confidence head → 条件接受概率 → prefix survival；scheduler 结合引擎吞吐曲线动态选验证长度。

玩具：

```text
S_k = Π_{i=1..k} conf_i
k* = argmax_k  S_k * throughput[k]
```

例子（`demo_dspark`）：

| k | conf 前缀积 S_k | thr[k] | S×thr |
|---:|---:|---:|---:|
| 1 | 0.900 | 1.0 | 0.900 |
| 2 | 0.765 | 1.4 | **1.071** |
| 3 | 0.383 | 1.6 | 0.612 |
| 4 | 0.153 | 1.3 | 0.199 |
| 5 | 0.046 | 1.0 | 0.046 |

选 **verify_len=2**：第 3 位 conf 掉到 0.5 后，再长的验证期望吞吐下降。

### 自检

1. 为何不总是验证满 5 个 draft？**后面位存活率低时，多验的开销买不回接受收益。**
2. DSpark 与主干 CED 的关系？**DSpark 是独立后训的 draft 模块；CED/CSA2 属于骨干前向。**

---

## D. FP4 全局 KV

### 本次讲解位置

```text
章节：models/deepseek-v4.1-flash
小节：FP4 KV
知识点：分组 scale + 低比特码；存 FP4、算前反量化
上次：DSpark
下次：Hierarchical Sparse Indexer
PTX：不适用
```

### 为什么现在讲这个

报告把全局 KV（常驻 HBM）压到约 **890 bytes/token**，约为 V4-Flash 的 1/4；其中 CSA2 层间复用与 **FP4 主 KV** 相乘。只谈架构复用、不谈精度，算不出这条存储曲线。

### 机制

契约（玩具 `fake_fp4_*`）：

```text
x[..., D]
  → pad 到 group 对齐
  → 每 group 一个 scale = max|x|
  → q = round(x/scale*7) ∈ [-7,7]   # 教学用 15 档，不是硬件 FP4 位形
  → 使用前：x̂ = q/7 * scale
```

自检：`[1,4,16,32]` KV round-trip，`mse≈0.005`，形状不变。字节粗算：fp16 4096 → 伪 fp4+scale ≈ 1536（量级演示，非报告 890B 公式复现）。

### 自检

1. scale 按什么粒度存？**玩具按最后一维的 group；生产实现按内核/硬件 FP4 布局，但都是“码 + scale”。**
2. FP4 作用在哪类 cache？**主/全局 KV；SWA 本地 KV 的持久化策略另由 Bounded Replay 处理。**

---

## E. Hierarchical Sparse Indexer

### 本次讲解位置

```text
章节：models/deepseek-v4.1-flash
小节：Hierarchical Sparse Indexer
知识点：Full 建 block 候选池；Reindex 只在池内 top-k
上次：FP4 KV
下次：回到 DeepInfer 的 SWA Bounded Replay / layer_kv_map
PTX：不适用
```

### 为什么现在讲这个

decoder 里多个 Reindex 若每次对全上下文打分，长上下文 indexer 仍线性贵。层级 indexer 让**第一个 Full** 选出 block 候选池（报告：最多 2048 blocks × 8 positions ≈ 16384 候选），后续 Reindex 的搜索域变成常数级。这与 CSA2 的 Reuse（连 top-k 都复用）是不同旋钮。

### 机制

玩具（`build_candidate_pool` / `reindex_within_pool`）：

```text
Full:
  每 block 取 max score → top max_blocks 个 block
  → 每 block 再留 positions_per_block_cap 个位置 → pool

Reindex:
  只在 pool 内对 indexer score 做 top-k
  → 要求每个选中下标 ∈ pool
```

例子：`T=4,S=32`, block=4, max_blocks=3, cap=2 → `pool` 形状 `(4,6)`；reindex top-2 全部落在对应 pool 内。

### 自检

1. 候选池在哪一阶段引入？**报告写在 post-training，训练与推理用同一限制，避免 train/serve 搜索域不一致。**
2. Reuse 层要不要进池内重打分？**不要；Reuse 直接复用已有 top-k。**

---

## 已覆盖

- [x] 视觉 unshuffle + 插入
- [x] Engram N-gram hash + gate
- [x] DSpark draft + survival 调度
- [x] FP4 KV 伪量化 round-trip
- [x] Hierarchical Sparse Indexer 候选池

生产向已展开：

- [swa-bounded-replay.md](swa-bounded-replay.md)（交叉 [`../deepinfer/swa-bounded-replay.md`](../deepinfer/swa-bounded-replay.md)）
- [mega-mhc.md](mega-mhc.md)
- [engram-prefetch.md](engram-prefetch.md)
- [hierarchical-indexer-topk.md](hierarchical-indexer-topk.md)（E 节选择算法展开：`select_candidate_blocks` 五步、16,384 巧合）
