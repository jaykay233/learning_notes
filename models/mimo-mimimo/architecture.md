# MiMiMo：HySparse2 上的 expert-tied loop（~700B）

> 论文：[Scaling Looped Language Models: Regularization and Efficiency in Depth](https://arxiv.org/abs/2612.13385)
> （Xiaomi LLM-Core + SJTU LUMIA，arXiv:2612.13385，约 2026-12-08）
> **研究披露，无公开权重 / 推理代码。** 产品线里的 MiMo-V2.6 见 [`../mimo-v2.6-flash/architecture.md`](../mimo-v2.6-flash/architecture.md)；
> looped 机制族谱见 [`../inkling-2-mini/looped-transformer.md`](../inkling-2-mini/looped-transformer.md)。

## 本次讲解位置

```text
章节：models/mimo-mimimo
小节：MiMiMo 架构与三种 loop 对比
知识点：HySparse2 self/cross-decoder + expert-tied loop（只共享 experts）
上次：MiMo-V2.6-Flash 的 SWA/GA；inkling looped-transformer 机制四问
下次：HySparse2 论文细节 / MiMo-V3 开源后对照实现（待发布）
PTX：不适用
```

## 为什么现在讲这个

「MiMo」是小米已开源的产品系列；**MiMiMo** 是另一件事：在约 **700B** MoE（HySparse2）上做受控 loop 实验，并把效果最好的那种叫 MiMiMo。

若把名字当成 V2.6 的马甲，会去 HF 找不存在的 checkpoint。若把 loop 理解成「整层权重全共享再跑一遍」，会漏掉论文真正选中的设计：**两遍只绑 experts，attn / router / norm 各有一份**。这决定参数增量是 **+0.74%** 还是 depth upcycling 的 **+38%**，也决定 serving 要不要再存一整份专家库。

---

## 1. 心智模型

```text
预训练 HySparse2（~700B / ~24B active，47 层）
        │
        ├─ self-decoder  L0–23   自己算 KV（SWA；全局层 11、23）
        └─ cross-decoder L24–46  不自己算 KV（bridging / reuse）

MiMiMo 改动：把 L2–23 整块再跑一遍（第二 pass）
        │
        └─ 两遍之间：experts 共享；其余（attn、router、norm…）各一份
           → 有效深度 47 → 69 层/token
           → 参数大约 +5.3B（+0.74%）
```

口语：**同一段 self-decoder 多算一趟；专家只存一份，读头/路由按趟分开。**

---

## 2. 底座 HySparse2（论文口径）

| 项 | 值 |
|---|---|
| 总参 / 激活 | ~700B / ~24B per token |
| 层数 | 47（编号 0–46） |
| self-decoder | L0–23；SWA 为主；**全局层 11、23** |
| cross-decoder | L24–46；本层不算 K/V |
| KV bridging | cross 全局层从 L11 / L23 的输入建 KV |
| KV reuse | cross 稀疏层复用下方全局层的 KV |
| MoE | 每 token **8 / 384** experts；被 loop 的层里专家约占该层参数 **98%** |

YOCO 风格含义：prefill 可以在 self-decoder 结束后交棒；长上下文的 KV 主要在前半与两个全局锚点上形成。

---

## 3. 三种 loop + 对照

都从同一预训练 checkpoint 出发；第二遍都覆盖 **L2–23**（22 层）；算力上都是 69 层/token。差别在「执行顺序」和「共享什么」。

| 变体 | 执行 | 共享 | 参数增量 |
|---|---|---|---|
| **layer loop** | 每层原地 ×2（Sequence：1,1,2,2,…） | 全共享 | +0 |
| **model loop** | 整块 ×2（Cycle：整段再来一遍） | 全共享 | +0 |
| **expert-tied loop（= MiMiMo）** | 整块 ×2 | **只共享 experts**；attn/router/norm 两遍各一份 | **+0.74%（~5.3B）** |
| vanilla | 无第二遍 | — | 0 |
| depth upcycling | 整块 ×2 | **什么都不共享**（第二遍整份复制） | **+38%（~271B）** |

论文结论（700B SFT）：

1. **整块再跑**优于**每层原地跑两遍**（model loop ≫ layer loop）。
2. 在**已预训练**模型上，**只绑 experts** 优于全共享（expert-tied ≫ model loop）。
3. expert-tied 与 upcycling 在 agent 基准上接近，参数代价约为其 **1/50**。

从零训练的小模型上，全共享有时更好——「预训练后再拆开 attn/router」这条路依赖已有权重对齐。

---

## 4. 伪代码（expert-tied 一趟）

无官方实现可跑；下面固定论文语义，便于对照 Inkling「全 core 共享」的差别。

```python
# 语义草图，非可运行仓库代码
# layers[2:24] = self-decoder block（22 层）
# 每个层 i 有：attn_p0 / attn_p1, router_p0 / router_p1, norm_*, experts（共享）

def forward_mimimo(x, pass_id: int):
    """pass_id in {0, 1}；experts 在两遍间同一份。"""
    for i in range(2, 24):
        layer = layers[i]
        attn = layer.attn[pass_id]
        router = layer.router[pass_id]
        norms = layer.norms[pass_id]
        experts = layer.experts  # shared across passes

        h = norms.pre_attn(x)
        x = x + attn(h)  # SWA 或（i in {11, 23}）全局
        h = norms.pre_ffn(x)
        # MoE: top-8 of 384，权重来自本 pass 的 router，计算体来自共享 experts
        x = x + moe(h, router=router, experts=experts)
    return x


def forward(tokens):
    x = embed(tokens)
    x = layers[0](x)
    x = layers[1](x)
    x = forward_mimimo(x, pass_id=0)  # 第一遍 L2–23
    x = forward_mimimo(x, pass_id=1)  # 第二遍：experts 同，attn/router 用 p1
    for i in range(24, 47):
        x = layers[i](x)  # cross-decoder：bridging / reuse 读的是第二遍后的锚点
    return lm_head(norm(x))
```

和 Inkling「中间 12 层权重整份 ×K」对比：MiMiMo 的大头（experts）仍共享，但 **每遍有独立的注意力与路由**，所以第二遍可以对同一批专家走出不同路由与不同注意力混合。

---

## 5. 数值轨迹（论文报告，SFT ~87B tokens）

训练：长程 agent 轨迹（均值约 84K tokens/条，158 源），同一数据顺序与超参；源最多重复 8 次。

| 对比 | 数字 |
|---|---|
| DeepSWE pass | vanilla **23.0%** → MiMiMo **44.0%**（upcycling 45.1%） |
| AutomationBench | 35.8% → **44.3%** |
| 内部 feature-request | 40.5% → **49.7%** |
| DeepSWE tokens/rollout | 122K → **83K**（约 −32%） |
| 内部 tokens/rollout | 77K → **49K**（约 −36%） |
| validation loss | vanilla 0.643 → loop **0.571**（upcycling 0.573） |
| 参数增量 | loop **+0.74%** vs upcycling **+38%** |

三句话收论文主张：

1. **参数高效**：加不到 1% 参数，接近「整块复制」的深度。
2. **结构正则**：重复数据上 train loss 更高、val/held-out 更低；共享本身在起作用（小模型加重训时，无共享的同深度会过拟合）。
3. **token 高效**：过更多任务，每条 rollout 更短。

---

## 6. 常见误读

| 误读 | 实际 |
|---|---|
| MiMiMo = MiMo-V2.6 的别名 | 是 HySparse2 + expert-tied loop 的研究名；**无权重** |
| loop = 所有权重两遍共用 | MiMiMo 只共用 **experts** |
| +0.74% 所以算力也几乎不变 | 深度 47→69，**每 token FLOPs 明显增加**；省的是参数/显存里的第二份专家 |
| layer loop 和 model loop 一样 | 同层同次数，但顺序不同；论文里整块 Cycle 更好 |
| cross-decoder 也 loop 了 | 第二遍只盖 **L2–23**；24–46 仍跑一遍 |
| 已可当 MiMo-V3 下载 | 公开表述是 V3 前的基础研究；落地以日后开源为准 |

---

## 7. 自检

1. MiMiMo 循环的是哪一段？有效层数怎么变？
   **答：** self-decoder 的 L2–23；47 → 69 层/token。

2. expert-tied 共享什么、不共享什么？参数大约加多少？
   **答：** 共享 experts；attn/router/norm 两遍各一份；约 +0.74%（~5.3B）。

3. 和 depth upcycling 比，算力与参数各怎样？
   **答：** 第二遍层数相同（算力同量级）；upcycling 再复制专家 → +38% 参数。

4. 为什么说它自带正则？
   **答：** 重复轨迹上 train loss 高于 vanilla，validation/held-out 更低；无共享的同深度在加重训时更容易过拟合。

5. 和 Inkling looped core 的关键差别？
   **答：** Inkling 倾向整段 core 权重共享；MiMiMo 在 MoE 上只绑专家，让每遍保留独立 attn/router。

---

## 8. 已覆盖 / 下一知识点

已经覆盖：

- [x] MiMiMo 与 MiMo 产品线的边界（研究 vs 权重）
- [x] HySparse2 self/cross-decoder 与 KV bridging/reuse
- [x] layer / model / expert-tied 三种 loop + upcycling
- [x] 参数 / 正则 / token 效率三组论文数字
- [x] 与 Inkling 式全共享 loop 的对照

下一知识点：

- HySparse2 原文（Wei et al., 2026）里 sparse/global 与 oracle token 的细节
- MiMo-V3 开源后：实现是否沿用 expert-tied，以及 serving 里第二遍 KV 怎么缓存

## 来源

- [arXiv:2612.13385](https://arxiv.org/abs/2612.13385) *Scaling Looped Language Models: Regularization and Efficiency in Depth*
- 罗福莉公开表述：MiMo-V3 开源前的基础研究成果之一（新闻报道，2026-12）
