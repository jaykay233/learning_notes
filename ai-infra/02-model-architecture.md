# 第 2 章 模型架构（学习笔记）

来源：[02-模型架构](https://bojieli.github.io/ai-infra-book/manuscripts/02-%E6%A8%A1%E5%9E%8B%E6%9E%B6%E6%9E%84.html)

**口径**：一次乘加 = 2 FLOPs；BF16 = 2 字节/元素；\(1\ \mathrm{GiB}=2^{30}\) 字节。

**本章目标**：把「8B 模型」拆成可代入的 \(M\)（存储）、\(F\)（运算）、\(R\)（读写）。计算图：节点定 \(F\)，边定数据量与先后依赖。

**已经覆盖**：2.1 全部 → 2.2 全部 → 2.3 全部 → 2.4.1–2.4.2 MoE（路由 + 批内读取）。

**下一知识点**：2.4.3 共享专家与潜空间计算。

---

## 进度清单

- [x] 2.1.1 序列依赖与因果计算图
- [x] 2.1.2 模型配置与张量结构
- [x] 2.1.3 注意力计算与位置编码
- [x] 2.1.4 前馈网络与前向计算量
- [x] 2.2.1 Prefill、Decode 与状态复用
- [x] 2.2.2 内存占用与数据访问量
- [x] 2.2.3 生成完整回答的计算量与状态读写量
- [x] 2.3.1 多头注意力与 KV 共享
- [x] 2.3.2 MLA 与 Gated MLA
- [x] 2.3.3 局部窗口、压缩与稀疏索引
- [x] 2.3.4 线性注意力与有限状态递推
- [x] 2.3.5 混合注意力的状态构成
- [x] 2.3.6 每 token 存多少、每步 decode 读多少
- [x] 2.4.1 稠密 FFN 与专家路由
- [x] 2.4.2 批内权重读取量
- [ ] 2.4.3 共享专家与潜空间
- [ ] 2.5 网络形状
- [ ] 2.6 五模型比较

---

## 2.1.1 序列依赖与因果计算图

```text
本次讲解位置
章节：第 2 章 模型架构
小节：2.1.1 序列依赖与因果计算图
知识点：RNN 同层串行 vs 因果 Transformer 同层可并行；生成的跨调用依赖
上次：（本章起点）
下次：2.1.2 模型配置与张量结构
```

### 为什么现在讲这个

第 1 章用 \(M/F/R\) 估时间下界，但哪些运算能同时开干还没定。同一句「处理一段序列」，RNN 和 Transformer 的等待完全不同。

### 术语

| 词 | 含义 |
|---|---|
| 词元 | 词表里的一个条目 |
| token | 词元在序列里的一次出现；用位置索引区分 |
| 因果 | 位置 \(t\) 只能用 \(\le t\) 的信息 |

网格：横轴 = 位置，纵轴 = 层。

### RNN vs 因果 Transformer

RNN：\(h_t=f(x_t,h_{t-1})\) → **同层横向串行**。4 token × 3 层、资源充足，最长链 = 12。

因果 Transformer：第 \(l\) 层位置 \(t\) 读上一层 \(\le t\) 的表示。掩码限制信息来源，**不要求同层按位置排队**。最长链 = **层数 3**。仍有深度方向等待。

| | RNN | 因果 Transformer |
|---|---|---|
| 同层等待 | 前一 token 位置 | 无（位置之间） |
| 已知输入最长链（4×3） | 12 | 3 |

生成再加跨调用依赖：下一输入 = 本次输出。Prefill 同层可并行；decode 调用之间串行。

### 自测

1. 掩码呈三角形，是否意味着四个已知 token 必须一个个算？→ 否。
2. 资源充足时 RNN/Transformer 处理 4 已知 token、3 层墙钟单位？→ 12 / 3。
3. 生成第 2 个输出还必须等什么？→ 第 1 个输出已定并作为新输入。

---

## 2.1.2 模型配置与张量结构

```text
本次讲解位置
小节：2.1.2
知识点：从矩阵尺寸算一层参数量与运算量；m=BP
下次：2.1.3
```

### 为什么现在讲这个

2.1.1 只回答谁等谁。要填 \(F\) 和 \(M\)，得知道每个节点矩阵有多宽、本次有多少行。

### 通用投影

\[
X\in\mathbb{R}^{m\times k},\ W\in\mathbb{R}^{k\times n},\ Y=XW
\quad\Rightarrow\quad N_W=kn,\ F=2mkn
\]

\(m\) 翻倍 → \(F\) 翻倍、权重不变；\(n\) 翻倍 → 权重与 \(F\) 都翻倍。

### Qwen3-8B 配置

\(L=36,\ d=4096,\ f=12288,\ n_Q=32,\ n_{\mathrm{KV}}=8,\ d_h=128,\ V\approx152\mathrm{k}\)。

| 符号 | 含义 |
|---|---|
| \(B,P,S\) | 请求数、本次新输入 token 数、已有上下文长度 |
| \(m=BP\) | 本次投影/FFN 行数；decode 常 \(P=1\Rightarrow m=B\) |
| \(m_{\mathrm{out}}\) | 实际做词表投影的行数；只预测下一 token 时常 \(=B\) |

### 一层线性参数（例题）

\[
\begin{aligned}
N_{\mathrm{proj}}&=2\times4096^2+2\times4096\times1024=41\,943\,040\\
N_{\mathrm{FFN}}&=3\times4096\times12288=150\,994\,944\\
F_{\mathrm{linear}}&=2m(N_{\mathrm{proj}}+N_{\mathrm{FFN}})=385\,875\,968\,m
\end{aligned}
\]

尚不含注意力 \(QK^\top/AV\)（依赖 \(N_{\mathrm{pair}}\)）。短上下文时 FFN 约占这些主投影参数的 78%。

---

## 2.1.3 注意力计算与位置编码

```text
小节：2.1.3
知识点：Q/K/V、GQA、N_pair、F_attn；与投影行数 m 分开记账
```

### 为什么现在讲这个

\(F_{\mathrm{linear}}\propto m\) 只覆盖投影和 FFN。上下文变长时，按「查询×历史」涨的是注意力交互。

### Q / K / V 与 GQA

同一隐藏向量经三套权重得 \(Q,K,V\)。Qwen3：\(W_q\) 为 \(4096\times4096\)；\(W_k,W_v\) 各 \(4096\times1024\)。GQA：32 个 \(Q\) 头、8 组 KV，每 4 个 \(Q\) 头共用 1 组。

\[
A=\mathrm{Softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}}+\mathcal{M}\right),\quad O=AV
\]

「注意力权重」= 本次算出的系数，不是模型参数。另有 QK Norm、RoPE。

### 配对与算量

\[
N_{\mathrm{pair}}=B\left(PS+\frac{P(P+1)}{2}\right)
\]

长方形 \(PS\) + 三角形 \(P(P+1)/2\)。

\[
F_{\mathrm{attn}}=4\,n_Q\,d_h\,N_{\mathrm{pair}}=16384\,N_{\mathrm{pair}}
\]（一层）

| 改什么 | \(m\) | \(N_{\mathrm{pair}}\) |
|---|---|---|
| 只加长 \(S\) | 可不变 | 每个新 token 点积变多 |
| 纯 prefill \(P\) 翻倍 | 翻倍 | 约四倍 |
| 拆成独立短请求 | 可相同 | 变小（跨界配对消失） |

### 为何 \(n_{\mathrm{KV}}\) 减半时 \(F_{\mathrm{attn}}\) 不变

\(F_{\mathrm{attn}}\) 按 **\(n_Q\)** 计：每个 \(Q\) 头仍要对所用 \(K\) 做点积、对所用 \(V\) 加权。GQA 是多个 \(Q\) **点同一份（或本组）KV**——省存/载，不省「每个头各算一遍」的乘加。

---

## 2.1.4 前馈网络与前向计算量

```text
小节：2.1.4
知识点：SwiGLU；整模 F_matrix；8K prefill vs 1-token decode
```

### SwiGLU

\[
\mathrm{FFN}(X)=\bigl[\mathrm{SiLU}(XW_{\mathrm{gate}})\odot(XW_{\mathrm{up}})\bigr]W_{\mathrm{down}}
\]

参数 \(3df\)；算量 \(6mdf\)。一层骨架：注意力 → 残差 → FFN → 残差。

### 整模主公式

\[
F_{\mathrm{matrix}}
=36\bigl(385\,875\,968\,m+16\,384\,N_{\mathrm{pair}}\bigr)
+2\,m_{\mathrm{out}}\times4096\times151936
\]

书中对照：8K prefill ≈ **133.6 TFLOPs**；8K 后再 decode 1 token ≈ **20.0 GFLOPs**。Decode 不再对旧 token 做投影/FFN，旧 \(K,V\) 从缓存读。

---

## 2.2.1 Prefill、Decode 与状态复用

```text
小节：2.2.1
知识点：为何缓存 K/V 不缓存 Q；c_KV=144 KiB/token
```

Prefill：已知 \(P\) 个 token，同层可并行。Decode：普通串行常 \(P=1\)，跨调用串行。

因果下旧位置 \(K,V\) 可保留。下一步用**新 \(Q\)** 打旧 \(K\)、汇旧 \(V\) → 长期存 **K 和 V**，不存旧 \(Q\)。

\[
c_{\mathrm{KV}}=2\cdot L\cdot n_{\mathrm{KV}}\cdot d_h\cdot b_{\mathrm{KV}}
=2\cdot36\cdot8\cdot128\cdot2=144\ \mathrm{KiB/token}
\]

\(H=8192\) → \(M_{\mathrm{KV}}\approx1.125\ \mathrm{GiB}\)。

---

## 2.2.2 内存占用与数据访问量

```text
小节：2.2.2
知识点：权重 / 状态 / 临时；M vs R；B*
```

| 类别 | 寿命 |
|---|---|
| 权重 | 多次调用共用，常驻 |
| 上下文状态 | 随请求保留、追加 |
| 临时激活 | 用完可释 |

**\(M\)** = 此刻还留着的字节；**\(R\)** = 执行中读写累计字节。同一物理权重可既占 \(M\) 又计入本步 \(R\)。

例：共享权重读 \(R_W\approx15.14\ \mathrm{GB}\)，每请求 8K KV = 1.125 GiB 各读一次：

\[
B_*=R_W/(c_{\mathrm{KV}}H)\quad\Rightarrow\quad H=8192\text{ 时 }B_*\approx13
\]

上下文越长，批内权重复用收益越早被独立 KV 读追上。

---

## 2.2.3 生成完整回答的计算量与状态读写量

```text
小节：2.2.3
知识点：n_d=G−1；R_old；累计读可达存储千倍
```

\(H=S+P\)，\(n_d=G-1\)。Prefill 产出第 1 个输出；再 decode \(n_d\) 步。最后返回的 token 通常尚未再入模，可不为其留 KV。

\[
R_{\mathrm{old}}=c_{\mathrm{KV}}\left[n_d H+\frac{n_d(n_d-1)}{2}\right]
\]

例：\(S=0,P=8192,G=1025\) → 结束存约 **1.27 GiB**，累计读约 **1224 GiB**（近千倍）。

\[
F_{\mathrm{decode,total}}=n_d F_0+a\left[n_d H+\frac{n_d(n_d-1)}{2}\right]
\]

固定部分 ∝ \(n_d\)；括号项含随生成变长的平方贡献。

---

## 2.3.1 多头注意力与 KV 共享

```text
小节：2.3.1
知识点：MHA / GQA / MQA；减 n_KV 降容量，F_attn 仍按 n_Q
```

| 名称 | KV 组数 |
|---|---|
| MHA | 每 Q 头一份 |
| GQA | 每组 Q 共享一份（Qwen3：32Q/8KV） |
| MQA | 全部 Q 共用 1 份 |

\(n_{\mathrm{KV}}\) 减半 → \(c_{\mathrm{KV}}\)、\(W_k/W_v\) 减半；\(F_{\mathrm{attn}}\) 不变（仍按 \(n_Q\)）。

---

## 2.3.2 MLA 与 Gated MLA

```text
小节：2.3.2
知识点：latent c；结合律两条路径；Gated = MLA + 输出门控
```

### 为什么现在讲这个

GQA 减组数；MLA 减每 token **宽度**（存低维 \(c\)）。

### 数据路径（DeepSeek / Kimi 同源）

```text
x → q_a → q_lora → Norm → q_b → q_nope + q_rope
x → kv_a → [kv_latent | k_rope]
              │              └─ 短维位置支路（与 latent 并列，不是从 latent 长出）
              └─ 秩 R（如 512）→ kv_b → k_nope 与 v
```

**从 `kv_latent` 升维出来的是 `k_nope` 和 `v`。`k_rope` 是并列短支路。一般没有 `v_rope`。**

### 最后 attention 怎么算

\[
q=[q^{\mathrm{nope}};q^{\mathrm{rope}}],\quad
k=[k^{\mathrm{nope}};k^{\mathrm{rope}}]
\]

\[
s_j=\frac{q\cdot k_j}{\sqrt{d}},\quad
a=\mathrm{softmax}(s+\mathrm{mask}),\quad
o=\sum_j a_j v_j
\]

点积 = 内容支路 + 位置支路；**汇出的是单一 \(v\)**。RoPE（若启用）只旋 Q/K 的 rope 段。

### 结合律：紧凑 vs 展开缓存

\[
qK^\top=q(cU_k)^\top=(qU_k^\top)c^\top
\]

| 路径 | Cache |
|---|---|
| 展开 | 先升维成各头 K/V 再存（胖） |
| 紧凑 | 存 \(c\)（+ rope 支路）；每步变换当前 \(q\) |

Kimi 例：24 层 MLA，8K，BF16 紧凑 \(512+64\) 维 → **216 MiB**；展开约 **11.25 GiB**。条数仍 ∝ \(H\)。

### Gated MLA

在 `attn_out` 上：`attn_out = attn_out ⊙ sigmoid(g_proj(x))`，再 `o_proj`。
**Gated MLA = MLA 骨架 + 输出门控**；不是另一套注意力公式。Kimi 常 `mla_use_nope`：MLA 侧不旋 RoPE，位置更多靠 KDA。

---

## 2.3.3 局部窗口、压缩与稀疏索引

```text
小节：2.3.3
知识点：SWA / CSA / HCA；封块缓冲；存、扫、选中三条账
```

### 三个对象

| 对象 | 作用 |
|---|---|
| SWA | 读最近 \(W\)（常 128）个**本层**位置 |
| 全局压缩条目 | 长期、更少条；「全局」≠ 每次读全部 |
| 索引 K | 先打分选条，再 gather 主状态 |

### V4-Flash 拼法（约）

纯窗口 2 + CSA 21（4:1 + top-k）+ HCA 20（128:1，读全部粗条目）。

**CSA 封块**：大约每 **4** 个新 token 封 **1** 条可查询长期记录。未满 4 的在**压缩器缓冲**（单独计容量，一般还不能当正式全局条目被 top-k）。V4 CSA 封块节奏是 4，一条记录汇总时可能看相邻约 8 token（重叠）；V4.1 CSA2 取消重叠。HCA 约每 128 封 1 条。

三条账可不同比例：保存条目 ∝ \(S/\text{比}\)；索引扫描 ∝ 已存索引；选中上限可固定（如 512）。

### SWA 是否每层都读

- 有 SWA 的层：读**本层自己的**窗口（不是全网共享一个 window buffer）。
- CSA/HCA 层：窗口 + 全局压缩（及索引）。
- 纯窗口层：只有窗口。
- 普通 Qwen3-8B 全注意力：无这套 SWA 分支。

### SWA vs Compressed（答疑钉死）

| | SWA 局部窗口 | Compressed 全局 KV |
|---|---|---|
| 粒度 | 近期**按 token 槽**（角色类似以前的逐 token KV） | 压缩块/条目 |
| 长度 | 只约 128，不是全长历史 | 长历史 |
| 归属 | 每层一份 | 少数 Full 写、多层层共享 |

推理部署主路径：**一般不长期保留「每层 × 全历史 × 完整胖 KV」**；长尾靠 compressed，近期靠 SWA。

---

## 2.3.4 线性注意力与有限状态递推

```text
小节：2.3.4
知识点：定长状态矩阵；KDA；读写不随 H 涨
```

列表型历史（GQA/MLA/CSA）→ 条目随 \(H\) 涨。递推：改写定长 \(\mathcal{S}\)：

\[
\mathcal{S}_t=\mathcal{S}_{t-1}+k_tv_t^\top,\quad o_t=q_t^\top\mathcal{S}_t
\]

KDA：门控/衰减 + delta 修正；仍是定长关联矩阵。Kimi：69 层 × 约 6 MiB ≈ **414 MiB** FP32；一步理想读+写 ≈ **828 MiB**，不随 \(H\) 涨。Prefill 块式峰值可高于最终状态大小。

---

## 2.3.5 混合注意力的状态构成

```text
小节：2.3.5
知识点：M_fixed + c_state·H；交点 H_*
```

\[
M_{\mathrm{state}}(H)=M_{\mathrm{fixed}}+c_{\mathrm{state}} H,\quad
H_*=M_{\mathrm{fixed}}/c_{\mathrm{state}}
\]

**\(H\)** = 上下文 token 个数（常 \(H=S+P\)）。
**\(M_{\mathrm{fixed}}\)** = 几乎不随 \(H\) 变的状态字节：KDA 矩阵、短卷积槽、已满 SWA 等。
**\(c_{\mathrm{state}} H\)** = 全局 KV/MLA/压缩条目等斜坡。

| 模型 @8K 量级 | 约计 |
|---|---|
| Kimi 紧凑 MLA+KDA+卷积 | ~649 MiB；\(H_*\approx16.4\mathrm{K}\) |
| Qwen3.6 注意力侧 | ~222 MiB；\(H_*\approx3168\) |

预算 \(< M_{\mathrm{fixed}}\) 时，缩 \(H\) 也装不下。V4 容量曲线常呈**封块阶梯**。

---

## 2.3.6 每 token 存多少，每次 decode 读多少

```text
小节：2.3.6
知识点：三量分开；CED；跨层共享；Full / Reindex / Reuse
```

比上下文成本同时看：① 平均 B/token；② 长度 \(N\) 时全局驻留；③ 一步 decode 逻辑读（可 ≠ 驻留）。

| 模型路径 | B/token | 8K 全局 | 每步读（约） |
|---|---|---|---|
| Qwen3-8B GQA | 147456 | 1152 MiB | 1152 MiB |
| Kimi 紧凑 MLA | 27648 | 216 MiB | 216 MiB |
| V4-Flash 生产 | 3514 | 27.5 MiB | 12.6 MiB |
| V4.1 Flash 生产 | 890 | 7.0 MiB | 11.4 MiB |

### CED（V4.1）

前 20 层因果**编码器**产出全局 KV；后 20 层**解码器**查全局 + 本层 SWA。编码器仍是因果的。多数提示 token 主要走编码器；末尾 ≤128 做解码器窗口重放；**新生成 token** 仍过全部 40 层。

独立写全局 KV 仅约 4 层（2/8/14 为 2:1，第 20 层 1:1）；其余共享。平均约 **890 B/token**。

### Full / Reindex / Reuse

| 模式 | 行为 |
|---|---|
| Full | 生成/维护全局、索引、选取、注意力 |
| Reindex | 共享 KV；在**候选池**内用本层索引重选 top-512，再从**共享 compressed 全局 KV** gather |
| Reuse | 连选中条目一起复用 |

首个解码器 Full：全局打分 → 最多 \(2048\times8=16384\) **候选池**；本层仍可 top-512。后续 Reindex：**在 16384 池内再选 512 → gather 压缩主状态**。未进池的本轮后续选不回。

Compressed 全局 KV = 跨层共享的长期货架；SWA = 每层近期抽屉。

---

## 2.3 杠杆一览

| 杠杆 | 手段 |
|---|---|
| 组数 | GQA / MQA |
| 宽度 | MLA latent |
| 条目数 / 选读 | SWA、CSA/HCA、索引、候选池 |
| 定长 | KDA |
| 少存几层份 | V4.1 跨层共享 + CED |

---

## 综合自测（2.1–2.3）

1. 保持 \(BP\) 不变只加长 \(S\)：投影 \(F\) 与 \(N_{\mathrm{pair}}\) 谁变？
2. GQA 减半 \(n_{\mathrm{KV}}\)：\(c_{\mathrm{KV}}\) 与 \(F_{\mathrm{attn}}\)？
3. MLA 里 \(v\) 是否拆 nope/rope？注意力输出怎么汇？
4. CSA 压缩比 4：未满 4 个 token 的状态叫什么？
5. Reindex 是否扫描全量全局索引？
6. \(M_{\mathrm{fixed}}\) 能否靠把 \(H\) 缩到 0 消掉？

<details>
<summary>答案</summary>

1. 投影可不变；\(N_{\mathrm{pair}}\) 变大。
2. \(c_{\mathrm{KV}}\) 减半；\(F_{\mathrm{attn}}\) 不变。
3. 不拆；\(o=\sum a_j v_j\)，分数来自含 rope 支路的 \(q\cdot k\)。
4. 压缩器缓冲；封块后才进可查询长期条目。
5. 否；在候选池内重选再 gather。
6. 不能；固定块仍在。

</details>

---

## 2.4.1 稠密前馈网络与专家路由

```text
本次讲解位置
章节：第 2 章 模型架构
小节：2.4.1 稠密前馈网络与专家路由
知识点：总参数 vs 激活参数；top-k 路由；Qwen3.6 单专家尺寸与单 token 算量
上次：2.3.6 CED / compressed KV / Reindex
下次：2.4.2 实际运算量与批内权重读取量
```

### 为什么现在讲这个

2.3 减的是**上下文状态**。另一大头是**权重**：稠密 FFN 让每个 token 都过同一组大矩阵。MoE 把「盘上有多少参数」和「这个 token 实际用多少」拆开，服务时读写哪几份专家权重也由路由决定。

### 稠密 vs MoE

| | 稠密 FFN（如 Qwen3-8B） | MoE |
|---|---|---|
| 每个 token | 同一组 gate/up/down | 路由器选 \(k_{\mathrm{top}}\) 个专家（可另加共享专家） |
| 参数账 | 保存量 ≈ 每 token 用量 | 保存 \(E\cdot N_e\)；激活约 \(k_{\mathrm{top}} N_e\)（+ 共享） |

流程：输入 → 路由分数 → **top-k** → 各选中专家做 SwiGLU 式三次投影 → 按路由权重合并。专家内部仍是 gate / up / down。

### Qwen3.6-35B-A3B 数字

文本主干 40 层，\(d=2048\)；每层 **256** 路由专家，每 token 选 **8**，专家中间维 **512**，另有共享专家。

单个路由专家：

\[
N_e=3\times2048\times512=3\,145\,728
\quad(\mathrm{BF16}\approx6\ \mathrm{MiB})
\]

| 范围 | 约计 |
|---|---|
| 一层全部路由专家 | \(256\times6\ \mathrm{MiB}=1.5\ \mathrm{GiB}\) |
| 一 token 选中的 8 个 | \(48\ \mathrm{MiB}\) |
| 名称 A3B | 强调**激活**规模约 3B 量级 |
| 全文参数 | 约 346.6 亿；BF16 权重约 69.3 GB |

专家 \(e\) 收到 \(t_e\) 行时：gate/up 为 \([t_e,2048]\times[2048,512]\)，down 为 \([t_e,512]\times[512,2048]\)，矩阵算量 \(6 t_e\times2048\times512\)。各专家相加得本层路由专家总算力。

符号：

| 符号 | 含义 |
|---|---|
| \(E\) | 路由专家总数 |
| \(k_{\mathrm{top}}\) | 每 token 选中个数 |
| \(N_e\) | 单专家参数量 |
| 每层保存 | \(E N_e\) |
| 单 token 专家矩阵工作 | 约 \(2 k_{\mathrm{top}} N_e\) |

增大 \(E\) → 可选参数集合变大；单 token 算力主要随 \(k_{\mathrm{top}}\) 或专家尺寸涨，不随「盘上专家总数」自动涨。

### 自测

1. 「35B-A3B」里两个数字各指什么？
2. \(E\) 加倍、\(k_{\mathrm{top}}\) 与 \(N_e\) 不变：盘上参数与单 token 专家 FLOPs？
3. 共享专家和路由专家在「谁必须跑」上有何不同？

<details>
<summary>答案</summary>

1. ~35B 级总参数；A3B ≈ 每 token 激活约 3B。
2. 盘上约翻倍；单 token 专家 FLOPs 基本不变。
3. 共享：本层全部 \(m\) 行都走；路由：只有分到该专家的 \(t_e\) 行走。

</details>

---

## 2.4.2 实际运算量与批内权重读取量

```text
本次讲解位置
章节：第 2 章 模型架构
小节：2.4.2 实际运算量与批内权重读取量
知识点：F_expert 看 sum t_e；R_expert 看不同专家数 U；均匀 vs 集中可差 32 倍
上次：2.4.1 总参数 vs 激活参数
下次：2.4.3 共享专家与潜空间计算
```

### 为什么现在讲这个

2.4.1 的 \(2 k_{\mathrm{top}} N_e\) 是**单个 token** 的专家工作。一批 token 同时路由时，算力仍大致由总分派次数决定，但**权重读取**取决于本批碰到了多少个**不同**专家。路由一分散，HBM 上要搬的专家矩阵可以差一个数量级。

### 两本账

不丢弃分派时 \(\sum_e t_e = B k_{\mathrm{top}}\)（decode 一步常 \(m=B\)）：

\[
F_{\mathrm{expert}} = 2 N_e \sum_e t_e = 2 N_e B k_{\mathrm{top}}
\]

\[
R_{\mathrm{expert}} = b_W N_e U
\]

| 符号 | 含义 |
|---|---|
| \(t_e\) | 专家 \(e\) 本批收到的 token（行）数 |
| \(U\) | 本批实际访问的**不同**专家个数 |
| \(F\) | 按「行 × 专家」累加 → 与总分派次数绑定 |
| \(R\) | 按「读了几份不同权重」计 → 与 \(U\) 绑定 |

### 例题：同样 512 次分派，读取差 32 倍

\(B=64\) decode，每 token 选 8 → 总分派 \(64\times8=512\)。

| 情形 | \(U\) | 每专家约 \(t_e\) | 每层路由专家理想读（BF16） |
|---|---|---|---|
| 均匀铺到 256 专家 | 256 | 2 | **1.5 GiB**（整层专家） |
| 集中到同一组 8 专家 | 8 | 64 | **48 MiB** |

两种情形 \(F_{\mathrm{expert}}\) 相同（都是 512 行进专家矩阵）；\(U\) 差 32 倍 → \(R\) 差 32 倍。
40 层路由专家盘上合计约 60 GiB；集中时本批触达权重仅约 \(40\times48\ \mathrm{MiB}=1.875\ \mathrm{GiB}\)。

直觉：集中时同一份 \(W\) 服务 64 行，复用高、读取少；均匀时许多专家只有 2 行，读得多、GEMM 也更碎。

### 和整模算力对照（书中）

Qwen3.6，8K 上下文、\(B=1\) decode ≈ **7.33 GFLOPs**，小于 Qwen3-8B ≈ **20 GFLOPs**（更窄主干、线性注意力层、每步只跑选中专家+共享）。
**总参数大 ≠ 每步算力大**；服务时还要看路由造成的 \(U\)。

### 自测

1. \(B,k_{\mathrm{top}},N_e\) 固定，只改路由从均匀到集中：\(F_{\mathrm{expert}}\) 与 \(R_{\mathrm{expert}}\)？
2. 为何「激活参数相同」推不出「本批权重流量相同」？
3. 均匀分派对 GPU 核效率还有什么影响（除字节数外）？

<details>
<summary>答案</summary>

1. \(F\) 基本不变；\(R\) 随 \(U\) 下降而下降。
2. 激活按 token×\(k_{\mathrm{top}}\) 计；流量按不同专家份数 \(U\) 计。
3. 许多小 \(t_e\) 的瘦 GEMM，权重复用差、启动与带宽开销占比更高。

</details>

---

## 下一节预告

**2.4.3**：共享专家（全 \(m\) 都跑）与潜空间专家（先降维再进专家）；V4-Flash / Kimi 尺寸怎么加进 \(F\)。
