# 层级 Indexer TopK：Top-512 与 2,048 候选块怎么选

> 参考实现：[DeepSeek-V4.1-Flash `inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/inference/model.py)（`select_candidate_blocks` / `Indexer.forward`）
> 池概念与玩具：[`extensions.md`](extensions.md) E. Hierarchical Sparse Indexer（`build_candidate_pool`）

## 本次讲解位置

```text
章节：models/deepseek-v4.1-flash
小节：Hierarchical Sparse Indexer —— TopK 与候选块选择
知识点：块级 max 聚合 → top-2048 块 → 展开 16,384 位置掩码；Reindex 池内重打分 Top-512
上次：extensions.md E（候选池概念与玩具）
下次：未排
PTX：不适用
```

## 为什么现在讲这个

extensions E 用玩具给了"块 max → top 块"的形状，但没钉住真实选择规则：块内聚合是 max 还是 sum？最新块会不会落选？块选完怎么变回位置掩码？各层搜索域 65,536 / 131,072 / 16,384 怎么来的？还有一个记错高发点：**16,384 在两个地方出现纯属巧合**，容易把"top-2048 块再展开"记成"切块后全保留"。

## 1. 各层搜索域（128 Ki 上下文）

| 层 | 打分行数 | 输出 | 行的来源 |
|---|---|---|---|
| L2 / L8 / L14 | 65,536 | Top-512 | 压缩历史 KV（m=2，每 2 token 一行，`CTX//2`） |
| L20 | 131,072 | Top-512 **＋ 2,048 候选块** | 全局 KV（m=1，每 token 一行） |
| L24 / L28 / L32 / L36 | 16,384 | Top-512（覆盖上一个源层的） | 读 L20 候选块（2,048 块 × 8 行） |
| 其余 32 层 | 0 | 沿用最近源层 Top-512 | —— |

注意 L20 的 Top-512 是**直接从 131,072 行里出的**，候选块是并行的另一份输出、给下游 Reindex 用，不是 Top-512 的漏斗上游。

## 2. `select_candidate_blocks`：2,048 块的五步选择

调用点：`Indexer.forward` 里仅候选源层（L20）执行；config 为 `candidate_topk_blocks=2048`、`candidate_block_size=8`。

1. **全量打分**：`index_score = einsum(q, index_k)` 对全部 `end_pos // ratio` 位置；越界（`>= compress_lens`）先置 `-inf`。
2. **块内 max 聚合**：pad 到 8 的倍数后每 8 个位置一块，块分 = 块内 8 个位置分数的 **max**（不是 sum）：

   ```python
   scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
   scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
   ```

3. **钉住最新块**：最后一个（可能未满 8 行的）块强制 `+inf`，最近上下文永不落选：

   ```python
   last = (compress_lens - 1) // block_size
   scores = scores.masked_fill(torch.arange(num_blocks, ...) == last, torch.inf)
   ```

4. **块级 topk**：`scores.topk(min(2048, num_blocks))`；选中块里值为 `-inf`（全越界）的丢弃。
5. **展开回位置掩码**：`keep.repeat_interleave(block_size, dim=-1)[..., :width]` → 布尔位置掩码即 `shared_attn.candidates`，最多 2,048 × 8 = 16,384 个位置。

下游 L24/28/32/36 各自的查询只在这个掩码内重打分，选自己的 Top-512。

## 3. 数字巧合：两个 16,384

```text
131,072 位置 ──每 8 个一块──▶ 16,384 个块 ──top 2,048 块──▶ 16,384 个位置
                            (全量块数)      (丢掉 87.5%)     (最终候选池)
```

- 全量块数 = 131,072 / 8 = 16,384
- 入选位置数 = 2,048 × 8 = 16,384

**两者相等纯属巧合**（`CTX / block_size == topk_blocks * block_size`）。`candidate_block_size` 或 `candidate_topk_blocks` 一改就不再相等，别按这个巧合心算。

## 4. 性能模型怎么计价（decode-atlas 口径）

- L20 的候选块选择**不单独计价**：按 131,072 行全量打分/读取计费（`rows×8192` FLOPs、`rows/65G rows/s` 速率上限、`rows×68 B` HBM 读），块 max 与 topk 塞进打分后的固定 ~2.8 µs（top-512 归并 2.0 + 发布 0.8）。
- Reindex 层按**只 gather 16,384 候选行**的恒定成本计费（论文声称的常数级路径）。
- **未决 fork**：参考实现的 Reindex 其实是"全量打分再 mask"（`index_score.masked_fill(~shared_attn.candidates, -inf)`），只 gather 是论文/部署内核假设；直接 gather 与全扫后掩码的**数值等价性未验证**（decode-atlas layers.js 与 AUDIT_DEEPSEEK_V41_FLASH_MAX F1 都点名了这个分叉）。
- 打分速率上限有两个版本：65 G 行/s（decode-atlas 跑的 stock_tp4）与 55 G 行/s（EIGHT_B200 主点），对文档数字时别混。

## 自检

1. 块分是块内 max 还是 sum？**max。**
2. 最新块会不会落选？**不会，强制 `+inf` 钉住，哪怕未满 8 行。**
3. Reindex 层是"从 2,048 里选 512"吗？**不是——从 2,048 块展开出的 16,384 个位置里各选自己的 Top-512。**
4. 两个 16,384 是一回事？**巧合：全量块数 = 入选位置数；配置一改就不等。**
5. 参考实现的 Reindex 只扫 16,384 行？**不是，参考代码全量打分后 mask；恒定成本是论文/部署内核路径，数值等价待验证。**
6. L20 的 Top-512 是从候选块里选出来的？**不是，Top-512 直接来自 131,072 行全量打分；候选块是给下游 Reindex 的并行输出。**
