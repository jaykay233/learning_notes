# Rail-Optimized 拓扑里的 rail

```text
本次讲解位置
章节：communication
小节：Rail-Optimized 拓扑与通信模式的带宽差异
知识点：rail 是按 GPU 编号对齐的一条通路，同 rail 走 leaf，跨 rail 经过 spine
上次：50 · NVSHMEM put / get / quiet / signal
下次：同 rail 与跨 rail 的可用带宽差
```

## 为什么现在讲这个

Rail-Optimized 拓扑把同号 GPU 接到同一台 leaf。要判断一种通信模式能用多少带宽，先要能指出一条消息走的是本 rail 的 leaf，还是要绕到 spine。rail 就是这个判断用的单位。

## rail 指什么

Rail 是集群里按 GPU 编号划分出来的一条通信轨道。同一台机器上的第 `i` 张 GPU，和它对应的第 `i` 张网卡，接到第 `i` 台 leaf 交换机上。其他节点上同样编号的 GPU 和 NIC 也接到这台 leaf。

一条 rail 包含三部分：

- 各节点上编号相同的 GPU
- 这些 GPU 各自对应的同号 NIC
- 连接这些 NIC 的那一台 leaf

8 卡节点上通常有 8 条 rail，编号从 0 到 7。

```text
Node A                              Node B
+----------+                        +----------+
| GPU0-NIC0|---- Leaf0 (Rail0) -----| NIC0-GPU0|
| GPU1-NIC1|---- Leaf1 (Rail1) -----| NIC1-GPU1|
| GPU2-NIC2|---- Leaf2 (Rail2) -----| NIC2-GPU2|
|   ...    |         ...            |   ...    |
| GPU7-NIC7|---- Leaf7 (Rail7) -----| NIC7-GPU7|
+----------+                        +----------+

各 Leaf 通过 Spine 互联
```

| rail | 成员 | 接入的 leaf |
|---|---|---|
| Rail0 | 各节点的 GPU0、NIC0 | Leaf0 |
| Rail1 | 各节点的 GPU1、NIC1 | Leaf1 |
| Rail7 | 各节点的 GPU7、NIC7 | Leaf7 |

## 同 rail 与跨 rail 的路径

同一条 rail 上的通信，例如 Node A 的 GPU0 发给 Node B 的 GPU0：

```text
Node A GPU0 -> NIC0 -> Leaf0 -> NIC0 -> Node B GPU0
```

路径只经过 Leaf0。两端 GPU 编号相同，属于 Rail0。

不同 rail 之间的通信，例如 Node A 的 GPU0 发给 Node B 的 GPU3：

```text
Node A GPU0 -> NIC0 -> Leaf0 -> Spine -> Leaf3 -> NIC3 -> Node B GPU3
```

GPU0 在 Rail0，GPU3 在 Rail3。流量先上 Leaf0，再经过 spine，到达 Leaf3，然后进入对端 NIC3。

同一节点内部的 GPU 之间，数据还可以走节点内的 NVLink 或 NVSwitch。rail 描述的是出节点之后、经过 NIC 和 leaf 的那一段。

## 为什么按编号对齐

很多集合通信按本地 GPU 编号对齐：各节点的 GPU0 彼此交换，GPU1 彼此交换。同号 GPU 之间的流量留在自己的 rail 和 leaf 上，各条 rail 并行使用各自的 leaf。跨编号的流量走 spine，多条跨 rail 流会共享 spine 的上行带宽。

因此模式之间的可用带宽差，首先来自路径：同 rail 的流量使用该 rail leaf 的端口带宽；跨 rail 的流量还要占用 spine。MoE 的 all-to-all 按专家路由选择目标，目标编号与本地 GPU 编号没有固定对齐关系，跨 rail 的比例会升高。这一点与 [40 · 集合通信与拓扑](./40-rdma-collective-topology.md) 里的 rail 对齐假设一致。

## 一个具体例子

设每条 NIC 到 leaf 的链路带宽为 400 Gb/s，8 条 rail 各自有一台 leaf。

同号交换时，8 条 rail 可以同时传输：

```text
Rail0: Node A GPU0 -> Node B GPU0    400 Gb/s
Rail1: Node A GPU1 -> Node B GPU1    400 Gb/s
...
Rail7: Node A GPU7 -> Node B GPU7    400 Gb/s
合计上限：8 × 400 = 3200 Gb/s
```

若 8 路流量都从 Rail0 出发、发往其他 rail，它们先共享 Rail0 进入 spine 的上行。上行同样按 400 Gb/s 计时，这 8 路共享这一段，而同号交换时每一路独占自己 rail 的 400 Gb/s。

脚本 [`51_rail_path.py`](./51_rail_path.py) 按源 GPU 编号和目标 GPU 编号给出路径，并统计一批消息里同 rail 与跨 rail 的条数。消息集合是 8 条同号消息 `(i, i)`，再加上 GPU0 发往 GPU0 到 GPU7 的 8 条消息。同号消息有 8 条，`(0, 0)` 再计入 1 条，同 rail 共 9 条。`(0, 1)` 到 `(0, 7)` 是跨 rail，共 7 条。

```bash
cd ~/Downloads/learning_notes
python3 communication/51_rail_path.py
```

预期输出：

```text
A.GPU0 -> B.GPU0  rail 0 -> 0  path: NIC0 -> Leaf0 -> NIC0
A.GPU0 -> B.GPU3  rail 0 -> 3  path: NIC0 -> Leaf0 -> Spine -> Leaf3 -> NIC3
same-rail messages: 9
cross-rail messages: 7
```

## 自测

1. Rail3 包含哪些设备？
2. Node A 的 GPU2 发给 Node B 的 GPU2，经过哪一台 leaf？要不要经过 spine？
3. Node A 的 GPU2 发给 Node B 的 GPU5，路径经过哪些交换机？
4. 8 条 rail、每条 400 Gb/s 时，同号交换的合计带宽上限是多少？
5. 为什么同号 GPU 之间的集合通信适合放在 rail-optimized 拓扑上？

<details>
<summary>答案</summary>

1. 各节点的 GPU3、NIC3，以及 Leaf3。
2. 只经过 Leaf2，路径在同一条 Rail2 上，不经过 spine。
3. Leaf2、Spine、Leaf5。
4. `8 × 400 = 3200` Gb/s。
5. 同号通信留在各自的 rail 和 leaf 上，8 条 rail 可以同时使用各自的 leaf 带宽。

</details>
