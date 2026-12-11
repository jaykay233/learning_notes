# DeepSeek-V4.1-Flash：40 层结构会话梳理

> 把一次「按层 / mHC / Engram / Index / SWA replay」口头梳理落成可回看的笔记。
> 分册细节仍以现有文档为准：[`architecture.md`](architecture.md)、[`mega-mhc.md`](mega-mhc.md)、
> [`../deepseek_v4/mhc.md`](../deepseek_v4/mhc.md)、[`swa-bounded-replay.md`](swa-bounded-replay.md)、
> [`extensions.md`](extensions.md)、[`reference/reference.md`](reference/reference.md)。

## 本次讲解位置

```text
章节：models/deepseek-v4.1-flash
小节：40 层结构会话梳理
知识点：层表 + mHC mixes/fold/post + Engram gated ADD + reuse/reindex + SWA bounded replay
上次：reference/ 官方拓扑；mega-mhc / engram-prefetch / swa-bounded-replay 分册
下次：对照 megakernel / SGLang 绑定做逐步 golden（可选）
PTX：不适用
```

## 为什么现在讲这个

分册笔记分别讲了 CED/CSA2、mHC 流量、Engram prefetch、SWA 有界重放，但口头追问时仍容易把几件事拧在一起：

- `compress=2` 和「跑 Index」是不是一回事
- `mixes` 算出来的 `pre` 是不是给本层 fold 用
- Engram 是加进 `x` 还是加进 4 路 `R`
- bounded replay 是不是整段 prefix 重算
- 文档里的 encoder/decoder 是不是换了一种模型

本篇用**同一套符号**把 40 层地图、mHC 接线、Engram 写入、Index 职责、SWA replay 串成一条可复述的链。读完应能不看图口述整网数据流，并指出每个术语落在哪一层、哪条 KV。

---

## 1. 整网骨架

```text
embed(ids) → 复制成 hc=4 份 streams R ∈ R^{4×5120}   # 合计 20480
          → for L in 0..39:
                [L∈{1,14}: Engram gated ADD → R'']
                block: mHC + Attn(window ± compressed sparse) + MoE
          → hc_pre 折回 5120 → RMSNorm → lm_head
          → MTP / DSpark（采 L37–39 hidden；配置上还有 3 层 nextn）
```

跨 decode 步真正持久的是：**各层 window KV ring、compressed/global KV、位置**。
`pre_mix`（mHC 的 pre）只在一次 forward 内跨子层传递。

| 项 | 值 |
|---|---|
| backbone / 含 MTP | 40 / 43 |
| dim / head_dim | 5120 / 512 |
| Q LoRA / O LoRA / O groups | 1280 / 1024 / 8 |
| MoE | 384 routed + 1 shared，top-6 |
| mHC | `hc_mult=4`，sinkhorn 20，`hc_eps=1e-6` |
| window | 每层独立 ring，`W=128` |
| Engram | L1、L14；max_ngram=4，8×256 → gather **6144** floats/步 |
| DSpark 采层 | 37、38、39 |

---

## 2. 40 层能力表

### 2.1 压缩比

| 层 | `compress_ratio` | 含义 |
|---|---|---|
| L0–1 | 0 | 只有 128 window，无 compressed 通路 |
| L2–19 | **2** | 有 compressed；`compress_len = pos // 2`（约 2:1） |
| L20–39 | **1** | 有 compressed；`compress_len = pos // 1`（与 token 等长） |
| MTP | 0 | 配置数组尾部三个 0 |

每层（`ratio>0`）attention 看两档：

```text
① window：本层 ring，最近 128
② compressed：共享长上下文 latent，经 Indexer topk=512 稀疏读取
```

### 2.2 谁写库、谁选址

| 角色 | 层号 | 行为 |
|---|---|---|
| **kv_source（Full / write）** | 2, 8, 14, 20 | 写共享 `compress_kv` |
| **index_source** | 2, 8, 14, 20, 24, 28, 32, 36 | 本层 query 跑 Indexer，更新 `topk_idxs` |
| **Engram** | 1, 14 | attention 前 gated ADD 进 `R` |

口语对照（与 CSA2 文档一致）：

| 说法 | 行为 |
|---|---|
| **reuse** | 不写 compressed KV，也不跑 Indexer；读共享库 + 已有 topk |
| **reindex** | 重跑 Indexer，更新 topk；不写库（如 24/28/32/36） |
| **write + reindex** | kv_source 兼 index_source（2/8/14/20） |

「跑 Index」= 在 compressed KV 上打分，选出 top-512 位置给 sparse attention。
Window 分支不需要 Index。

### 2.3 分段一览

```text
L0          window + MoE + mHC
L1          + Engram
L2–19       compress=2
              write+index @ 2,8,14；其余 reuse；L14 兼 Engram
L20         compress=1 的最后一个 kv_source（write+index）
L21–39      compress=1
              reindex @ 24,28,32,36；其余 reuse
              L37–39：DSpark target
```

### 2.4 Serving 里的 encoder / decoder 分界

这是 **调度/CED/bounded replay 用的功能切分**，模型本身仍是因果 decoder-only：

```text
L0–19   「encoder 侧」：建 compress=2 长上下文；全文 prefill 通常要跑
L20     交接：最后一个 kv_source，写 compress=1 global
L21–39  「decoder 侧」：不再写新 compressed；靠本层 window + 读已有库/选址
```

因此收尾 prefill 可以：全文跑前半+L20 compressed；只对最后 128 token 补后半 window；最后一行进 L39→head。

---

## 3. mHC：四路残差怎么进出算子

### 3.1 心智模型

普通残差：`x ← x + F(x)`，一条 5120 高速路。
mHC：残差抬成 **4 路** `R`；Attn/MoE 仍只吃一路 5120。进出靠：

| 算子 | 方向 | 公式 |
|---|---|---|
| `hc_pre` / **fold** | 4→1 | `x = Σⱼ pre[j] · R[j]` |
| `hc_post` / **展开** | 1→4 | `R'[j] = post[j]·x + Σᵢ comb[i,j]·R[i]` |

`post` 管「新计算写进各路多少」；`comb` 管「旧残差怎么在 4 路间重混」。
展开 = **整次 `hc_post`**，不是单独一个叫 post 的算子。

L0 进层时四路相同：`R[c] = embed`。L0 attn 的 fold 用 identity（取 copy0）。

### 3.2 `mixes` → 三个系数

每个子层（attn 一套 `hc_attn_*`，MoE 一套 `hc_ffn_*`）从当前 `R` 算出 24 维，再切开：

```text
R_flat = flatten(R)                         # 20480
mixes  = (R_flat @ Wᵀ) · rsqrt(mean(R_flat²) + ε)
mixes  = mixes ⊙ scale_expand + base        # scale 3 个数扩到 4+4+16

mixes[0:4]   → σ(·)+ε              → pre[4]
mixes[4:8]   → σ(·)×post_mult      → post[4]
mixes[8:24]  → reshape 4×4 + Sinkhorn(20) → comb[4,4]
```

权重形状：`fn: 20480→24`，`base: 24`，`scale: 3`。

**Sinkhorn（仅 comb）：**

```text
M ← softmax(M, dim=-1) + ε
M ← M / (列和 + ε)
重复 19 次：行归一化 → 列归一化
```

得到近似双随机矩阵（非负、行列和≈1），旧残差重混是凸组合，深层尺度更稳。

### 3.3 Single-pass：`pre` 错开一拍

同一次 `mixes` 里：

- `post`、`comb`：**马上**给本子层 `hc_post`
- `pre`：**留给下一个子层**的 fold

一层内部：

```text
──────── Attn ────────
R = streams_in
attn_mix = mixes(R; hc_attn_*)           → pre_A, post_A, comb_A
x = fold(R, pre_prev)                    # 上一层 FFN 的 pre；L0 = copy0
x = Attn(RMSNorm(x))
R = hc_post(x, R, post_A, comb_A)

──────── MoE ────────
ffn_mix = mixes(R; hc_ffn_*)             → pre_F, post_F, comb_F
pre_prev ← pre_F                         # 交给下一层 attn
x = fold(R, pre_A)                       # 本层 attn 的 pre
x = MoE(RMSNorm(x)) + shared
R = hc_post(x, R, post_F, comb_F)
```

整网收尾：`h = fold(R, 最后一层的 pre_F)`（无单独 `hc_head` 的 single-pass 路径）。

`pre` 消费顺序：

```text
L0.attn ← identity(copy0)
L0.moe  ← L0.attn 的 pre
L1.attn ← L0.moe  的 pre
…
head    ← L39.moe 的 pre
```

### 3.4 设计意义（极简）

- 4 路加宽的是**残差状态**，不是 Attn/MoE 宽度（专家算力不 ×4）
- `pre` 动态读出、`post/comb` 动态写回；`comb` 用 Sinkhorn 锁在双随机流形上
- single-pass 去掉「同层等本层 mixes」的二次读，部署可融 Mega-mHC

Golden 对照（dump 名）：`L*_in` 20480；`ct_pre/post/comb`；`*_apost_x` / `*_mpost_x` 5120；`*_apost` / `*_mpost` 20480。

---

## 4. Engram 怎么融进 `R`

只在 **L1、L14**，在该层 attention / 其 `hc_mixes` **之前**。
实现上常挂在 **L−1 的 MoE `hc_post` 之后**，产出 `R''` 给下一层 attn 读。

### 4.1 查表

```text
token ids → compress → 2/3/4-gram hash → FP8 表 gather
→ eg_emb：6144 floats = (4-1)×8×256
→ wkv 投影 → 每路一个 key_i + 四路共享一个 value
```

图像 span token：hash 侧 DEAD，无 Engram 项。

### 4.2 Gate（每一路 copy `i`）

```text
h = R'[i]
rstd = rsqrt(mean(h²)+ε) · rsqrt(mean(key_i²)+ε)
dot  = Σ(h ⊙ w_i ⊙ key_i) · rstd / √H
gate = σ( sign(dot) · √max(|dot|, clamp) )
R''[i] = h + gate · value
```

是 **gated ADD 进 4 路总线**，不是只改 fold 后的 `x`。
之后 L1/L14 的 mixes / fold 都作用在 `R''` 上。
`L*_eg_emb` 是 gather 行（wkv 输入），还不是残差本身。

Prefetch：hash 只依赖 token，可与前面 block 计算重叠（见 [`engram-prefetch.md`](engram-prefetch.md)）。

---

## 5. SWA Bounded Replay

### 5.1 问题

| KV | 持久 prefix cache |
|---|---|
| global / compressed | 会缓存、可命中 |
| 每层 SWA window ring | **不进**持久 cache（或易 miss） |

Prefix 常命中 global，但各层 128 ring 空着。精确补回约 `L×W` token，太贵。

### 5.2 做法

只把 **cached prefix 的最后 `W=128` token 再 forward 一遍**（口语：尾部 128 再 prefill 一截）：

```text
→ 主要重生各层 window ring
→ compressed/global 继续用缓存，一般不覆盖重写
→ 未缓存 suffix 照常算两种 KV
```

窗口可见域 clamp 到 replay 起点 `s`：

```text
J_bounded(i; s) = [max(s, i−W+1), i]
```

接受近似，不是与完整 prefill 逐位相同。
Encoder 路径服务「global hit + SWA miss」；Decoder 路径与 L20 分界对齐，收尾常只对尾部 W 跑后半层。

详见 [`swa-bounded-replay.md`](swa-bounded-replay.md)。

---

## 6. 一张总图

```text
embed ──×4──► R
              │
    ┌─────────┴─────────┐
    │ L1/L14: Engram    │  R'' = R + gate·value（每路）
    └─────────┬─────────┘
              │
    mixes → (pre↓下一拍, post/comb→本拍)
    fold(pre_prev) → Attn/MoE → hc_post
              │
    window ring (W=128, 每层)
    + compressed? ── write@2,8,14,20
                  ── index@…+24,28,32,36
                  ── else reuse
              │
    L39 后 fold(pre_F) → norm → head
```

Serving：global 可 prefix 命中；SWA miss → 尾部 128 bounded replay。

---

## 7. 常见拧在一起的点

| 说法 | 实际 |
|---|---|
| mixes 的 pre 给本层 fold | single-pass 下给**下一**子层；本层 fold 用上一拍 pre |
| post = 展开 | 展开是 `hc_post`，同时用 post **和** comb |
| compress=2 = 跑 Index | ratio 开 compressed 通路；Index 是另一次选址 |
| reuse 层不算 attention | 仍算本层 Q、SWA、sparse gather、O、MoE、mHC |
| encoder/decoder = Enc–Dec 模型 | 仍是因果 LM；是 CED/调度分界 |
| bounded replay = 整段 prefix 重算 | 只重算尾部 W，且主要补 SWA |
| Engram 改的是 fold 后的 x | 写的是 4 路 `R`，再进入该层 mHC/attn |

---

## 8. 自检

1. L0 的四路 `R` 从哪来？L0 attn 的 `pre` 是什么？
   **答：** embed 复制四份；identity / copy0。

2. `hc_mixes attn` 产出什么？其中 `pre_A` 谁用？
   **答：** `pre_A, post_A, comb_A`；`post/comb` 立刻 `hc_post`，`pre_A` 给本层 MoE 的 fold。

3. L24 和 L20 差在哪？
   **答：** 都可能 reindex；只有 L20（本段）写 compress=1 的 KV。L24 只选址。

4. Engram 的 value 几路共享？gate 几路各自算？
   **答：** value 共享；每路用自己的 `h` 与 `key_i` 算 gate。

5. Prefix 命中 global、缺 SWA 时做什么？
   **答：** 对 prefix 最后 128 token 做 bounded replay，重生 window ring；global 继续复用。

---

## 9. 已覆盖 / 下一知识点

已经覆盖：

- [x] 40 层 compress / kv_source / index_source / Engram 地图
- [x] reuse / reindex / write 口语与 CSA2 对齐
- [x] mHC：mixes 拆分、fold/post、Sinkhorn、single-pass 错拍
- [x] Engram：6144 gather、每路 gate、写入 `R`
- [x] SWA bounded replay：尾部 128 重算 + 窗口 clamp
- [x] encoder/decoder 作为 serving 分界（非 Enc–Dec 架构）

下一知识点（可选）：

- megakernel 绑定与 golden `L*_st` / `hc_coef` 逐步核对
- DSpark / MTP 与 L37–39 采 hidden 的接口形状

相关分册：

| 文档 | 内容 |
|---|---|
| [architecture.md](architecture.md) | CED + CSA2 玩具 |
| [reference/reference.md](reference/reference.md) | 官方 40 层模式序列 |
| [mega-mhc.md](mega-mhc.md) | Single-Pass / Mega 流量 |
| [../deepseek_v4/mhc.md](../deepseek_v4/mhc.md) | mHC 公式与伪代码 |
| [swa-bounded-replay.md](swa-bounded-replay.md) | 有界窗公式与代价 |
| [extensions.md](extensions.md) / [engram-prefetch.md](engram-prefetch.md) | Engram 与 prefetch |
