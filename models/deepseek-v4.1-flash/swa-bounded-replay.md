# SWA Bounded Replay：窗口公式与重放代价

> 可运行：[`toy_swa_bounded_replay.py`](toy_swa_bounded_replay.py)
> 部署/DeepInfer 细节交叉：[`../deepinfer/swa-bounded-replay.md`](../deepinfer/swa-bounded-replay.md)

## 本次讲解位置

```text
章节：models/deepseek-v4.1-flash
小节：SWA Bounded Replay
知识点：J_exact / J_bounded、精确 L·W 重放 vs 有界 W 重放、hit 回退 L-(W+B)
上次：extensions 五块机制
下次：Mega-mHC 激活读写
PTX：不适用
```

## 为什么现在讲这个

CSA2/FP4 压的是 **global KV**；SWA 局部分支若也持久化进 SSD，persistent footprint 几乎再翻一倍。V4.1 选择 **不把 SWA 放进持久 prefix cache**，miss 时用有界重放重建。代价公式算错会把「省存储」误写成「免费」——精确重建是 `L×W` token 量级，有界才是 `W`。

## 1. 心智模型

```text
prefix hit（global KV 在）
        │
        ├─ global / block KV → 直接复用，不重算
        └─ SWA miss
               ├─ 精确：重放约 L×W 个 token（依赖链）
               └─ 有界：只重放最近 W 个 token，SWA 可见域截断到重放段
```

Encoder 与 Decoder 各有一条有界路径：encoder 服务「global hit + SWA miss」；decoder 在 CED 下每次 prefill 末尾 `W` 个 token，重建供 decode 用的 decoder SWA（不进 prefix cache）。

## 2. 完整代码

文件：[`toy_swa_bounded_replay.py`](toy_swa_bounded_replay.py)

```bash
python3 models/deepseek-v4.1-flash/toy_swa_bounded_replay.py
```

## 3. 公式

精确因果滑窗：

\[
J_{\mathrm{exact}}(i)=[\max(0,i-W+1),\,i]
\]

重放起点 \(s\) 时的有界窗：

\[
J_{\mathrm{bounded}}(i;s)=[\max(s,i-W+1),\,i],\quad i\ge s
\]

精确重建 token 数上界：\(L\cdot W\)。有界：\(W\)。
token-layer 粗算：\(N_{\mathrm{tok}}\times L\)。

Hit 回退（DeepInfer QA 口径）：\(L_{\max}=L-(W+B)\)，例 \(B=6\)。

## 4. 数值轨迹

`W=128`, `s=1000`：

| i | exact | bounded | missing |
|---:|---|---|---:|
| 1000 | [873,1000] (128) | [1000,1000] (1) | 127 |
| 1063 | [936,1063] (128) | [1000,1063] (64) | 64 |
| 1127 | [1000,1127] (128) | [1000,1127] (128) | 0 |

最后一行：位置集合对齐后，**中间 token 的表示仍可能在截断历史上算出**，所以 K/V 不保证等于全历史精确路径。

Decoder 量级（20 层，W=128）：

| 策略 | tokens | token-layer |
|---|---:|---:|
| 精确 | 2560 | 51200 |
| 有界 | 128 | 2560 |
| 比 | 1/20 | 1/20 |

## 5. 常见误读

| 误读 | 实际 |
|---|---|
| 有界重放 = 无损恢复 | 接受 SWA 近似 |
| global hit 就不必重放 | SWA miss 仍可能重放末尾 W |
| i 的窗口长度已满 W 则状态精确 | 集合相同 ≠ 表示未受污染 |

## 6. 自检

1. \(J_{\mathrm{bounded}}\) 比 \(J_{\mathrm{exact}}\) 少看什么？**重放起点 \(s\) 之前的局部 token。**
2. 为何 persistent KV 能降到约 V4-Flash 的 1/8？**去掉持久 SWA（约半）× global 再压到约 1/4。**
3. Decoder 有界重放的结果进不进 prefix cache？**供当前 decode；按报告/QA 不写入持久 prefix。**
