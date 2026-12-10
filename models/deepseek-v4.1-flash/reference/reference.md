# DeepSeek-V4.1-Flash：结构对齐参考实现（随机初始化）

> 对齐 Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash` 的 `text_config` / `vision_config` 拓扑。
> **不加载官方权重**；`DeepseekV41ForCausalLM` 用 `initializer_range=0.02` 随机初始化。
> 玩具版见上一级 [`toy_v41_flash.py`](../toy_v41_flash.py)；本目录是完整层表与模块形状。

## 本次讲解位置

```text
章节：models/deepseek-v4.1-flash
小节：结构对齐参考实现
知识点：官方 40 层 CSA2 拓扑 + meta 建图 + 同拓扑 CPU smoke
上次：architecture.md / extensions.md 玩具与机制
下次：对照官方权重键名做 load_state_dict 映射（可选）
PTX：不适用
```

## 为什么现在讲这个

玩具把 CED/CSA2 讲清楚了，但层数、Full/Reindex 位点、Engram 挂点、MoE 专家数都缩过。要对「真实模型长什么样」做结构实验（算子形状、cache 生命周期、CED 清 cache），需要一份与 HF `config.json` 同拓扑的 `nn.Module` 树；权重可以随机，层模式序列必须与官方一致。

## 1. 与官方对齐的量

| 项 | HF `text_config` | `DeepseekV41FlashConfig` |
|---|---|---|
| layers | 40 | 同左 |
| hidden / heads / head_dim | 5120 / 64 / 512 | 同左 |
| Q/O LoRA | q=1280, o=1024, o_groups=8 | 同左 |
| MoE | 1 shared + 384 routed / top-6 | 同左 |
| SWA | 128 | 同左 |
| compress_ratios | 0×2 + 2×18 + 1×20（+nextn 0×3） | 主干前 40 项同左 |
| kv_source | 2,8,14,20 | 同左 → Full |
| index_source | 2,8,14,20,24,28,32,36 | 非 Full 时 → Reindex |
| Engram | layers 1,14；head_dim 256；n_heads 8 | 同左（词表规模用压缩表） |
| mHC | hc_mult=4, sinkhorn_iters=20 | 同左 |
| nextn / DSpark 挂点 | num_nextn_predict_layers=3 | `nextn_layers` + markov/conf |
| Vision | 32L, hidden 1024, patch 14, down=3 | 同左 |

故意未对齐到完整规模的一项：**Engram 哈希表**官方 `engram_num_embeddings` 约 3.8e8 量级，参考实现用 `engram_table_size=99092`（`engram_compressed_vocab_size`）占位，避免单表就把机器撑爆。层位点与 head 布局仍对齐。

## 2. 目录

```text
reference/
├── config.py           # 官方默认 + scaled_for_cpu_smoke()
├── modules.py          # RMSNorm / RoPE / MHC / MoE / Engram / Vision
├── attention.py        # CSA2Attention：SWA + Full/Reindex/Reuse
├── model.py            # DeepseekV41ForCausalLM
├── verify_structure.py # meta 结构 + CPU smoke
└── reference.md        # 本文
```

## 3. 运行自检

```bash
cd ~/Downloads/learning_notes
python3 models/deepseek-v4.1-flash/reference/verify_structure.py
```

两段检查：

1. **meta**：在 `torch.device("meta")` 上按官方宽表建模，核对 40 层模式序列、Engram/NextN 挂点；不分配真实权重存储。
2. **CPU smoke**：`scaled_for_cpu_smoke()` 保持同一 `layer_modes()`，缩小 hidden/专家数后做一次前向（含 vision 注入 + nextn 挂点）。

预期关键行：

```text
[meta] structure OK
[smoke] forward OK
self-check OK
```

## 4. 层模式序列（应与 HF 一致）

```text
L0-1:   swa_only
L2:     full (m=2)     ← kv_source
L3-7:   reuse
L8:     full
L9-13:  reuse
L14:    full           ← 兼 Engram
L15-19: reuse          ← L19 后写 encoder_final，清空 cache（CED）
L20:    full (m=1)     ← decoder CED：global KV ← encoder_final
L21-23: reuse
L24:    reindex
L25-27: reuse
L28:    reindex
…
L36:    reindex
L37-39: reuse          ← DSpark target 挂点区
```

## 5. 随机初始化用法

```python
from pathlib import Path
import importlib.util

# 或把 verify_structure 的加载方式包一层；核心是：
from models... # 目录名含 '-'，推荐用 verify 同款路径加载

# 官方结构（勿在普通 CPU 上 forward）
cfg = DeepseekV41FlashConfig()
model = DeepseekV41ForCausalLM(cfg)          # 随机权重

# 可跑前向的同拓扑缩小版
smoke = DeepseekV41ForCausalLM(cfg.scaled_for_cpu_smoke())
logits, traces = smoke(input_ids)
```

## 6. 自检

1. `layer_modes()` 是否与 `kv_source` / `index_source` / `compress_ratios` 推导一致？
2. decoder 第一层 Full（L20）的 `global_source` 是否为 `computed`，且发生在 encoder cache 清空之后？
3. L24 Reindex 是否 `fresh_topk`，L25 Reuse 是否 `reuse_topk`？
4. Engram 是否只在 layer 1 与 14 生效？
5. `num_nextn_predict_layers` 是否为 3，且 `return_nextn=True` 时 trace 带上 nextn 形状？
