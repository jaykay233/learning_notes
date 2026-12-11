# DeepSeek-V4.1-Flash：CED + CSA2 玩具前向

> 对照 Tech Report（arXiv:2609.19969）与本仓已有笔记：
> [`../deepseek_v4/architecture.md`](../deepseek_v4/architecture.md)、
> [`../deepinfer/architecture.md`](../deepinfer/architecture.md)。
> 可运行玩具：[`toy_v41_flash.py`](toy_v41_flash.py)。

## 本次讲解位置

```text
章节：models/deepseek-v4.1-flash
小节：CED + CSA2 玩具前向
知识点：encoder/decoder 分界、Full/Reindex/Reuse、SWA 与稀疏 global 双分支
上次：deepseek_v4 的 CSA/HCA + mHC；deepinfer 的 YOCO source/consumer
下次：structure-walkthrough.md（40 层 + mHC/Engram/Index/SWA replay 会话总图）；extensions.md
PTX：不适用
```

## 为什么现在讲这个

DeepSeek-V4.1-Flash 相对 V4-Flash 的核心变化，是把「长上下文贵」拆成两条可叠加的线：

1. **CED**：prefill 时 decoder 的 global KV 从 encoder 末层投影，不必对整段 prompt 再跑一遍 decoder 主干。
2. **CSA2**：global KV / indexer K / Top-K 在层间 Full → Reuse / Reindex，存储与检索分开省。

只读报告容易把 CED 的「KV 来源」和 CSA2 的「层间复用」混成一句「跨层共享」。玩具把两者拆开：encoder 末层写出 `encoder_final`；decoder Full 用这份 hidden 投影新的 main KV；其后 Reuse/Reindex 只碰 cache，不再从本层 hidden 生成 global KV。跑通这条数据路径之后，再读 DeepInfer 的 `layer_kv_map` 和真实层表才有落点。

## 1. 心智模型

真实规模（报告 §4.2.1）与玩具对照：

| 项 | DeepSeek-V4.1-Flash | 本玩具 |
|---|---|---|
| 层 | 40 = 20 enc + 20 dec | 8 = 4 enc + 4 dec |
| hidden | 5120 | 64 |
| 前两层 | 纯 SWA | 同左 |
| encoder CSA2 | m=2，组内 Full + 多个 Reuse | L2 Full(m=2), L3 Reuse |
| decoder CSA2 | m=1，Full / Reindex / Reuse 组 | L4 Full(m=1), L5 Reuse, L6 Reindex, L7 Reuse |
| MoE | 1 shared + 384 routed / top-6 | 1 shared + 8 routed / top-2 |
| mHC | hc_mult=4 + Sinkhorn / Single-Pass | hc_mult=4 线性混合（无 Sinkhorn） |
| 省略 | 视觉、Engram、DSpark、FP4 KV、层级 indexer | 全部省略 |

前向骨架：

```text
tokens
  → embed → mHC 扩成 hc_mult 路
  → Encoder layers
       SWA-only ×2
       CSA2 Full(m=2)  写出 main_kv + indexer_k + topk
       CSA2 Reuse      复用 cache，本层只算 Q + SWA KV
  → 记下 encoder_final = H_{L/2}
  → 清空 shared_cache（decoder Full 重新投影）
  → Decoder layers
       CSA2 Full(m=1)  global KV ← W(encoder_final)   ← CED
       CSA2 Reuse
       CSA2 Reindex    复用 main KV，本层重算 topk
       CSA2 Reuse
  → norm → lm_head
```

## 2. 完整可运行代码

文件：[`toy_v41_flash.py`](toy_v41_flash.py)（含全部 import、类、自检）。

运行：

```bash
python3 models/deepseek-v4.1-flash/toy_v41_flash.py
```

预期输出（数值级参数量可变，模式序列固定）：

```text
logits.shape     = (1, 16, 128)
n_params         = 2315328
layer modes      = ['swa_only', 'swa_only', 'full', 'reuse', 'full', 'reuse', 'reindex', 'reuse']
L0: mode=swa_only ...
L2: mode=full     ... src=computed       idx=fresh_topk  kv_len=8
L3: mode=reuse    ... src=reused_cache   idx=reuse_topk  kv_len=8
L4: mode=full     ... src=computed       idx=fresh_topk  kv_len=16
L6: mode=reindex  ... src=reused_cache   idx=fresh_topk  kv_len=16
self-check OK
```

`kv_len=8` 来自 T=16、encoder `m=2`；decoder `m=1` 时 `kv_len=16`。

## 3. 数据路径（按阶段）

### 3.1 CED

对 decoder Full 层：

```text
global_kv = W_global_kv(encoder_final)   # 不是 W(本层 hidden)
main_k/v  = nonoverlap_compress(global_kv, m=1)
```

Encoder Full 仍用本层 hidden。玩具在 `encoder_boundary-1` 层后保存 `encoder_final`，并清空 cache，迫使 decoder Full 重新投影——对应报告里「decoder global KV 来自第 L/2 层 hidden」。

### 3.2 CSA2 三模式

| 模式 | main KV / indexer K | Top-K | 本层仍算 |
|---|---|---|---|
| Full | 新算 | 新算 | Q、SWA KV、O |
| Reindex | 复用最近 Full | 新算 | Q、SWA KV、O |
| Reuse | 复用 | 复用 | Q、SWA KV、O |
| swa_only | 无 global | 无 | 仅 SWA |

报告还强调：CSA2 的压缩块**不重叠**，indexer K **从 main KV 投影**（不再像 V4 CSA 那样从 hidden 另开压缩 indexer 路径）。玩具的 `nonoverlap_compress` 与 `indexer_k_proj(gk)` 对应这两点。

### 3.3 SWA 与稀疏分支

每个 CSA2 层：

```text
attn = SWA(Q, K_local, V_local; window)
     + Sparse(Q, gather(main_kv, topk_idx))
```

窗口大小玩具为 8；真实 `n_win=128`。SWA Bounded Replay（只重放最近 `n_win`）不在本玩具里实现，见 [`../deepinfer/swa-bounded-replay.md`](../deepinfer/swa-bounded-replay.md)。

### 3.4 数值小例子

取 `T=16`、encoder Full `m=2`：

| 量 | 计算 | 结果 |
|---|---|---|
| token 数 | 给定 | 16 |
| 压缩槽数 | `16 // 2` | 8 |
| query `t=10` 可见槽 | `floor(10/2)=5` → 槽 `0..5` | 6 个候选 |
| sparse top-k | `min(4, 8)` | 每 query 选 4 槽 |

decoder Full `m=1` 时槽数=16，与 token 对齐；Reindex 只改 top-k，不改这 16 个 main KV。

## 4. 常见误读

| 误读 | 实际 |
|---|---|
| CED = 全模型只算一份 KV | encoder 仍逐层算；decoder **global** KV 从 encoder 末层投影，**SWA KV 仍按层** |
| Reuse 层不算 attention | Reuse 不算新的 main KV / topk，仍算本层 Q、SWA、稀疏 gather 与输出 |
| V4.1 还是 CSA+HCA 混排 | V4.1-Flash 主干是 **纯 CSA2**（加 SWA）；HCA 路径去掉了 |
| 玩具 mHC = 生产 mHC | 玩具只有多路线性混合；真实还有 Sinkhorn 与 Single-Pass / Mega-mHC 融合 |

## 5. 自检

1. Prefill 为何能少跑大约一半 decoder 主干？
   **答：** CED 让 decoder global KV 从 `H_{L/2}` 投影；长 prompt 的 global 路径不必在 decoder 再算一遍。

2. Full / Reindex / Reuse 各省什么？
   **答：** Reuse 省 KV 存储与 indexer；Reindex 省 KV 存储但重算 top-k；Full 三者都新算。

3. 玩具里 `L2 kv_len=8`、`L4 kv_len=16` 分别对应什么？
   **答：** encoder `m=2` 压缩；decoder `m=1` 不压缩。

4. consumer / Reuse 层还要不要本层参数？
   **答：** 要。Q、SWA KV、O、MoE、mHC 都在；共享的是 global main KV（及可选 top-k）。

5. 下一步挖哪块最能接上 DeepInfer？
   **答：** `layer_kv_map` / source-consumer 与 SWA Bounded Replay；本玩具的 `shared_cache` 与 `encoder_final` 是同一故事的缩小版。

## 6. 已覆盖 / 下一知识点

已经覆盖：

- [x] CED 分界与 decoder Full 的 KV 来源
- [x] CSA2 Full / Reindex / Reuse + 非重叠压缩
- [x] SWA + 稀疏 global 双分支
- [x] 缩小版 MoE 与 mHC 多路 residual
- [x] CPU 可跑自检脚本

扩展与生产向展开：

| 文档 | 代码 |
|---|---|
| [structure-walkthrough.md](structure-walkthrough.md) | （会话总图：层表 / mHC mixes / Engram gate / reuse·reindex / SWA replay） |
| [extensions.md](extensions.md) | [toy_extensions.py](toy_extensions.py) |
| [swa-bounded-replay.md](swa-bounded-replay.md) | [toy_swa_bounded_replay.py](toy_swa_bounded_replay.py) |
| [mega-mhc.md](mega-mhc.md) | [toy_mega_mhc.py](toy_mega_mhc.py) |
| [engram-prefetch.md](engram-prefetch.md) | [toy_engram_prefetch.py](toy_engram_prefetch.py) |
| [reference/reference.md](reference/reference.md) | `reference/`：HF 同拓扑随机初始化 + `verify_structure.py` |
