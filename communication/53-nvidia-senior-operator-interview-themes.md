# NVIDIA 高级算子面试主题卡（简历锚点）

```text
本次讲解位置
章节：communication / operators 交叉
小节：高级算子面试主题与简历定向追问
知识点：3DGS、bev_pool_v2 / Orin TRT、FlashAttention / EAGLE、MoE / vLLM、寒武纪→NVIDIA 迁移
上次：通算融合知乎第一章精读与面试题（52）
下次：DeepEP AR 与 flag 序（54）
```

## 为什么现在讲这个

高级算子岗很少只问「写个 GEMM」。面试官会按简历上的具体算子与平台，追问正确性边界、带宽账本、同步粒度，以及换平台后哪些不变量还在。下面按简历锚点列主题与定向题，不编造未给出的项目结论。

关联：[52 · 通算融合第一章面试](./52-comm-compute-overlap-zhihu-ch1-interview.md)、[operators/17 · CUDA 算子分析方法论](../operators/17-cuda-operator-analysis-methodology.md)。

---

## 1. 主题地图（按简历锚点）

| 锚点 | 面试官通常想听清的事 | 易被追问的边界 |
|---|---|---|
| **3DGS CUDA** | tile/bin 与高斯参数 gather；producer-consumer 流水；寄存器/占用率 | 同步粒度过粗导致气泡；occupancy 被寄存器打穿 |
| **bev_pool_v2 / Orin TRT** | 车规 SoC 上算子 → TRT plugin / tactics；拷贝引擎与 DLA 并发 | SM 与 DMA 抢资源；tactic 选错后的 fallback 路径 |
| **FlashAttention / EAGLE** | 同 kernel 藏 HBM；online softmax；投机解码与 draft/target 的算子分界 | 与 NCCL/TP 的 overlap 层次；varlen / paged KV 布局 |
| **MoE / vLLM** | EP dispatch/combine、GroupGEMM、连续批下空闲算力不稳定 | 动态路由 vs 双边集合；通信 SM 饱和点 |
| **寒武纪 → NVIDIA** | 把「核内流水 / 片上缓冲 / 同步」映射到 SM、SMEM、mbarrier/TMA | 假装有可移植 fine-grained barrier；Host API 伪 overlap |

---

## 2. 定向追问（每锚点 3–4 题）

### A. 3DGS

1. 渲染里的 tile/bin + producer-consumer，和 LLM 通算融合的 Warp Specialization 哪些设计模式可复用？最大陷阱是同步粒度、寄存器压力，还是占用率？
2. 高斯参数 gather 更像 LSU 小消息路径还是 TMA 大块路径？选错时 Nsight 上先看到什么？
3. 若要把 3DGS 流水经验迁到 MoE token 分发，你会保留哪一层抽象（stage 缓冲、角色 warp、完成信号），丢掉哪一层（具体指令）？

### B. bev_pool_v2 / Orin + TensorRT

1. bev_pool_v2 在 Orin 上走 CUDA kernel 还是 TRT plugin？tactic 搜索解决什么、解决不了什么？
2. CUDA / TRT 执行与 DLA、拷贝引擎并发时，有没有「通信/DMA 与 GEMM 抢 SM」的同构问题？你用 stream 做 overlap 时卡在哪些硬件天花板？
3. 车规延迟 SLA 下，你会用哪些代理指标代替数据中心里的「通信 SM 饱和点」实验？

### C. FlashAttention / EAGLE

1. FA 把 softmax 与 matmul 融在同 kernel 主要藏 HBM。若还要和 TP 的 NCCL overlap，stream 级、SM 分区级、Warp Specialization 级各自适用什么 batch / 消息大小？
2. EAGLE（或同类投机）里 draft 与 target 的算子边界在哪？哪些状态必须精确共享（KV / 位置），哪些可以近似？
3. varlen prefill 与 paged KV decode 下，地址映射错误会表现为数值噪声还是确定性错位？你如何分层对拍？

### D. MoE / vLLM

1. 专家负载不均、token 目的地每步变化时，为何单边 put+flag 比双边 All-to-All 更容易做细粒度 overlap？何时仍坚持 NCCL？
2. vLLM 连续批下「空闲算力」不稳定：overlap 策略绑模型结构（固定 TP/EP）还是绑 scheduler（按 batch 形状切换）？如何避免策略抖动？
3. 有人说 DeepEP Normal ~20 SM、LL ~8 SM 就能打满网卡。你如何在自己的集群上重测饱和点，并解释曲线「先升后平」？

### E. 寒武纪 → NVIDIA

1. 在寒武纪侧你熟悉的「核内流水 / 片上缓冲 / 同步」对应 NVIDIA 的哪些对象（SM、SMEM/TMEM、mbarrier、TMA）？
2. 同一套「同 kernel 通算融合」在 NVIDIA / Ascend / Orin 上可移植的最小公共子集是什么？哪些必须 per-arch 特化？
3. Host API「看起来异步」为何在 Device 语境下仍可能不是真 overlap？你会在 timeline 上点名哪两条证据？

---

## 3. 答题骨架（三层）

答高级算子题时，按三层陈述，避免只报 API 名：

```text
1. 问题形态：带宽 / 延迟 / 正确性序 / 资源配额，哪一个是主约束
2. 机制：同 kernel 与否、同步粒度、谁发通信、flag/fence 合同
3. 可证伪判据：Nsight 时间线、SM 占用、消息大小阈值、饱和扫参曲线
```

接到 PD-KV / MoE 时，主动区分：

| 层次 | 含义 | 典型手段 |
|---|---|---|
| 业务级 overlap | 多 stream / 异步拷贝盖大块气泡 | cudaMemcpyAsync、NCCL + compute stream |
| SM 分区 | 通信与计算硬/软隔离 SM | Green Context、Cooperative Launch |
| 真融合 | 同 SM、Warp Specialization、细粒度握手 | mbarrier、Device NVSHMEM put+计算穿插 |

细节展开见 [52](./52-comm-compute-overlap-zhihu-ch1-interview.md)。

---

## 4. 自检

1. 说出三种 overlap 层次，并各给一个简历场景例子。
2. Orin 上「通信 SM 饱和」的代理指标可以是什么？
3. MoE 动态路由下，双边集合最容易毁掉 overlap 的一步是什么？
4. 寒武纪经验迁到 NVIDIA 时，最不该假装可移植的是什么？

**参考答**:
1. 业务级：PD layer-wise KV 异步传；SM 分区：vLLM TP 留 ~4 SM 给 NCCL；真融合：同 kernel Producer put + Consumer GEMM。
2. 拷贝引擎利用率、DLA/GPU 并发占用、单层 KV 或 feature map 消息大小 × 延迟 SLA、profile 里 DMA 与 GEMM 是否互斥。
3. 收发双方对齐 shape / 参与集合的协商同步。
4. 细粒度 barrier / mbarrier 级握手（或与之同构的片上同步），不能当跨厂商公共 API。
