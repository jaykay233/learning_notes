# Mega-mHC / Single-Pass mHC：系数错位与激活流量

> 可运行：[`toy_mega_mhc.py`](toy_mega_mhc.py)
> mHC 背景：[`../deepseek_v4/mhc.md`](../deepseek_v4/mhc.md)

## 本次讲解位置

```text
章节：models/deepseek-v4.1-flash
小节：Single-Pass mHC 与 Mega-mHC
知识点：系数错位去掉同层依赖；(3n+2)d → (2n+2)d → 理想 (n+1)d 读/写
上次：SWA Bounded Replay
下次：Engram RDMA prefetch 时序
PTX：不适用（部署融合成 Mega-mHC kernel）
```

## 为什么现在讲这个

V4 的 mHC 在层内要先算完 residual 更新，再做一次 reduction 才能得到本层 mixing 系数 \(A_l\)，于是 **同一条 residual 会被多核反复读写**。V4.1 的 Single-Pass 把「本层用的系数」改成「上一层预测的系数」，同层依赖断开，部署侧才能把 residual update、input mixing、下一层系数预测融进 **一个 Mega-mHC**，把激活流量压到接近理想的一次读/一次写。

## 1. 心智模型

```text
原 mHC（同层）:
  读 X → 更新 residual → 还要再读 X 做 input mixing
  （因 A_l 依赖对本层 X 的 reduction）

Single-Pass:
  本层消费 (A,B,C)_{l-1}
  本层在扫 X 的同时累积预测 (A,B,C)_l 给下一层
  → 同层不再二次等待 A_l

Mega-mHC（部署融合）:
  按 hidden tile 扫一遍 X：混合输入 + 累加下一层系数 + pre-norm/FP8
  residual：读一次、写一次
```

\(n=\mathrm{hc\_mult}=4\)，\(d\) 为 hidden（真实 5120）。

## 2. 流量公式（报告口径）

| 路径 | 激活读写合计量级 |
|---|---|
| 原多核 mHC | \((3n+2)d\) |
| Single-Pass 公式 | \((2n+2)d\) |
| Mega 理想 | 读 \((n+1)d\) + 写 \((n+1)d\) |

代入 \(n=4\)：

| 路径 | 系数 | 相对 original 合计 |
|---|---:|---:|
| original | \(14d\) | 1 |
| single-pass | \(10d\) | 0.71 |
| mega 读+写 | \(10d\) | 0.71；相对「四核反复扫」报告称约减半 |

玩具打印真实 \(d=5120\) 的元素数，便于对照。

## 3. 完整代码

[`toy_mega_mhc.py`](toy_mega_mhc.py)：

- `traffic_*`：按公式计数
- `SinglePassMHC`：本层用传入 coeffs，再 `predict_coeffs` 给下一层（softmax 代替 Sinkhorn）

```bash
python3 models/deepseek-v4.1-flash/toy_mega_mhc.py
```

预期含：

```text
original  (3n+2)d total=71680
single-pass formula (2n+2)d total=51200
mega ideal reads=25600 writes=25600 total=51200
```

（\(14\times5120=71680\)，\(10\times5120=51200\)，\((4+1)\times5120=25600\)。）

## 4. 数据路径（融合核在干什么）

对每个 hidden tile：

1. 用 \((A,B,C)_{l-1}\) 做 input mixing（可叠 pre-norm）
2. 用同一 tile 累加预测 \((A,B,C)_l\) 所需统计量
3. 写出更新后的 residual tile（FP8 转换可融在尾部）

训练仍可用多核实现（错位只改系数归属）；**部署**走 Mega-mHC。

## 5. 常见误读

| 误读 | 实际 |
|---|---|
| Single-Pass = 去掉 mHC | 仍是 \(n\) 路流；改的是系数时序 |
| 玩具 softmax = Sinkhorn | 玩具只保证行随机；真实用 Sinkhorn-Knopp 约束 |
| 流量公式是 wall-clock | 是激活元素读写量级，不是耗时秒数 |

## 6. 自检

1. 为何原实现要二次读 \(X\)？**\(A_l\) 要等对本层 hidden 的 reduction。**
2. 错位之后本层吃谁的系数？**上一层预测的 \((A,B,C)\)。**
3. Mega 理想读写各多少？**各 \((n+1)d\)。**
