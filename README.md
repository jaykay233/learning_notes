# learning_notes

AI 编译器、GPU 编程、推理系统与模型架构的学习笔记，按主题分目录：

| 目录 | 侧重 |
|---|---|
| [`ai-infra/`](ai-infra/) | 《深入理解 AI Infra》书笔记（第 2 章模型架构；第 3 章推理与训练负载） |
| [`models/`](models/) | 模型架构（DeepSeek / GLM / Kimi / Qwen / MiMo / MiMiMo / Hunyuan Hy4 / Inkling 2 Mini（looped）…） |
| [`ascend-ai-compiler/`](ascend-ai-compiler/) | 昇腾版 AI 编译器 / 部署讲义（CANN、ATC、GE、om） |
| [`ascendc/`](ascendc/) | AscendC 算子：CPU 孪生环境、`add_custom`，以及自定义算子工程阅读（Host/Kernel、tiling、workspace） |
| [`operators/`](operators/) | 算子开发：从建模、正确性到性能与交付；含 Triton/Gluon、FlashMLA/FlashKDA、官方 FlashAttention varlen/paged KV，以及 DeepSelect 阈值式精确 TopK 读码 |
| [`mlc-tvm/`](mlc-tvm/) | MLC / TVM：TensorIR、Schedule、端到端模型与 tensorization |
| [`mlir-tutorial/`](mlir-tutorial/) | MLIR 实战：Operation 树、Toy Dialect、Pass、Pattern Rewrite 与 lowering |
| [`modern-gpu-programming-for-mlsys/`](modern-gpu-programming-for-mlsys/) | GPU layout、Tensor Core、pipeline、Blackwell TMEM，以及 CUDA kernel launch 机制 |
| [`DeepGEMM/`](DeepGEMM/) | DeepGEMM / CUTLASS 边界、MegaMoE dispatch/pull、FP8 scale 与 UTCCP 布局、L1/L2 epilogue |
| [`cuda-graph/`](cuda-graph/) | 推理 CUDA Graph、memory-saver、SGLang vs Inductor Trees |
| [`communication/`](communication/) | GPU 通信提交、GPU-initiated RDMA、Proxy / GDAKI / GPI、MoK 调度，以及低延迟 collective |
| [`inference-scheduling/`](inference-scheduling/) | vLLM/SGLang/TensorRT-LLM 的 token budget、DP attention、KV 抢占、EPLB、集群性能仿真、前缀 KV I/O、attention backend 的 KV 布局与 kernel 分派，以及单机 MoE 专家 offload |
| [`speculative-decoding/`](speculative-decoding/) | 投机解码收益（GPU vs LPU）、DFlash/DFlash 2 cache 与候选路径、Adaptive DHiSparse 的 draft KV 和 verification staging |
| [`heterogeneous-inference/`](heterogeneous-inference/) | GPU 资源池与 SRAM ASIC 的异构推理；SQD、AFD/AFlex、动态调频、KV 预取与性能边界 |
| [`torch_compile/`](torch_compile/) | `torch.compile` / Dynamo / FX / AOTAutograd / Dispatcher / make_fx 内部机制 |
| [`training/`](training/) | PyTorch 自动微分、fan-in/fan-out、训练并行、SP 布局转换与 Vocab Embedding、数据随机性与 SLURM |
| [`quantization/`](quantization/) | LLM 低比特量化、W4A8KV4、QoQ、KV4 Attention 与 SmoothAttention |

## 目录总览

```
ai-infra/                    # 《深入理解 AI Infra》书笔记
├── README.md
├── 02-model-architecture.md              # 第 2 章：已覆盖至 2.6.3（章完）
└── 03-inference-and-training-load.md     # 第 3 章：已覆盖至 3.1.2
ascend-ai-compiler/          # 原「AI 编译器」课 → 昇腾 CANN 全量改写
├── 00-syllabus-checklist.md
├── glossary.md
├── 01 … 20
├── labs/lab1…lab6
└── codes/lab1/              # Lab1：inputs / expected / Pass / MLIR 工具
ascendc/                     # AscendC CPU 孪生（Colima + CANN 9.x）+ 自定义算子工程阅读
├── README.md
├── 01-mse-loss-custom-op-reading.md  # Host/Kernel、tiling、workspace、双缓冲
├── code/mse_loss_trace.py            # CPU 复算 golden 与 tiling
├── scripts/setup_linux_cpu.sh
├── docker/Dockerfile
└── examples/add_custom/     # vector add；run.sh -r cpu -v Ascend910B1
operators/                   # 算子开发（CUDA / Triton / TileLang）
├── README.md
├── 01-triton-for-loops.md
├── 02-triton-matmul-blocked-kernel.md
├── 03-triton-low-memory-dropout.md
├── 04-triton-type-promotion.md
├── 05-triton-broadcasting-and-chained-comparisons.md
├── 06-triton-differences-from-numpy.md
├── 07-triton-gluon-programming-model-and-layouts.md
├── 08-triton-gluon-async-tma-and-pipelining.md
├── 09-triton-gluon-wgmma-and-tcgen05.md
├── 10-triton-gluon-persistent-warp-specialization.md
├── 11-triton-gluon-blackwell-dataflow-and-convolution.md
├── 12-triton-gluon-multicta-and-capstone.md
├── 13-flashmla-sparse-attention-reading-guide.md
├── 14-flashkda-kda-dataflow-reading-guide.md
├── 15-deepselect-threshold-topk.md
├── 16-official-flash-attention-varlen-paged.md
├── 17-cuda-operator-analysis-methodology.md
├── 18-muon-newton-schulz-update.md
├── 19-ols-least-squares.md
├── 20-text-watermarking.md
├── 21-interview-sm-structure.md
├── 22-interview-h-b-chip-floorplan.md
├── 23-interview-gpc-vs-tpc.md
└── code/
    ├── cuda/                # 原生 CUDA / WMMA
    ├── triton/              # Triton；含固定 revision 的 Gluon 教程归档
    └── tilelang/
mlc-tvm/                     # MLC / TVM 课程笔记
├── README.md
├── 01-tensor-program-abstraction.md
├── 02-tensorir-case-study.md
└── 03-end-to-end-model.md
DeepGEMM/                    # DeepGEMM / MegaMoE 概念与数据流学习
├── README.md
├── 01-deepgemm-project-and-kernel-model.md
├── 02-megamoe-dispatch-pull.md
├── 03-megamoe-x-sf-utccp-and-warp-roles.md
├── 04-megamoe-l1-l2-epilogue.md
├── 05-k-grouped-gemm-dataflow.md
└── 06-k-grouped-scheduler-cta-mapping.md
modern-gpu-programming-for-mlsys/  # MLSys GPU 编程课程笔记
├── README.md
├── 01-data-layout-and-named-axes.md
├── 02-replication-and-offset.md
├── 03-practice-and-corrections.md
├── 04-swizzle-layout.md
├── 05-ampere-mma-fragments.md
├── 06-warp-tile-and-k-pipeline.md
├── 07-hopper-wgmma-and-blackwell-tmem.md
├── 08-tma-tile-copy-and-synchronization.md
├── 08-tma-practice-and-solutions.md
├── 09-tensor-cores-tcgen05.md
├── 10-tmem-allocation-lifecycle.md
├── 11-mbarrier-phase-lifecycle.md
├── 12-clc-dynamic-scheduling.md
├── 13-tirx-first-kernel.md
├── 14-tirx-layout-api.md
├── 15-gemm-basics.md
├── 16-gemm-async-tma.md
├── 17-gemm-software-pipeline.md
├── 18-gemm-persistent-kernel.md
├── 19-gemm-warp-specialization.md
├── 20-gemm-two-cta-cluster.md
├── 21-flash-attention.md
├── 22-roofline-and-course-completion.md
├── 23-benchmarking-timing-boundary.md
├── 24-kernel-launch-pdl-and-dynamic-parallelism.md
└── 25-blackwell-dual-die-l2-and-mbarrier-scope.md
quantization/                # LLM 低比特量化与推理系统
└── 01-qoq-w4a8kv4.md       # QoQ / QServe：W4A8KV4、重排与 SmoothAttention
cuda-graph/                  # CUDA Graph 基础、SGLang 与 VMM
communication/               # Proxy、GDAKI/GPI、MoK、collective
inference-scheduling/        # token budget、KV 抢占、DP attention、EPLB、集群仿真、前缀 KV I/O、KV 布局、MoE offload
speculative-decoding/        # 投机解码
heterogeneous-inference/     # GPU 资源池 / SRAM ASIC 异构推理、SQD 与 AFlex
torch_compile/               # Dynamo、AOTAutograd、Dispatcher、make_fx
training/                     # autograd、初始化、训练并行、数据随机性与 SLURM
models/                      # DeepSeek / GLM / Kimi / Qwen / MiMo 架构笔记
```

完整昇腾讲义目录与学习顺序见 [ascend-ai-compiler/README.md](ascend-ai-compiler/README.md)。

```
cuda-graph/
├── 01-basics-and-memory-saver.md              # Graph 是什么；region / pause / resume
├── 02-sglang-cudagraph-vs-inductor-trees.md   # 录图粒度；CudaGraphRunner vs CUDAGraph Trees
├── 03-flavors-vmm-and-hijack.md               # 几种外壳对照；VMM；劫持换分配器
└── 04-vmm-scope-and-nvshmem.md                # VMM 的地址与物理页、适用版本，以及和 NVSHMEM 的分工
```

```
communication/
├── 01-proxy-gdaki-gpi.md                    # CPU Proxy / GDAKI / GPI；QP、WQE、提交路径
├── 02-mok-scheduling-and-buffers.md          # MoK：device schedule、pull/push、ring token buffer
├── 03-low-latency-collectives-and-synchronization.md  # Sentinel / credit / Multicast / LL128 / multimem
├── 04-deepep-v1-normal-dataflow.md            # DeepEP V1 normal：layout / rank dispatch / handle / combine
├── 05-deepep-v1-low-latency-dataflow.md       # DeepEP V1 low-latency：expert-major buffer / handle / weighted combine / hooks
├── 06-deepep-v1-normal-and-low-latency-dataflow.md # 两种模式完整端到端数据流与差异对照
├── 07-deepep-v1-get-dispatch-layout-kernel.md # 机内 get_dispatch_layout kernel：block 分工 / per-thread 计数 / token-rank 去重
├── 08-deepep-v1-barrier-block.md              # 机内跨 GPU barrier：分布式信号矩阵 / +T−T 原子操作 / warp 投票
├── 09-deepep-v1-notify-dispatch.md            # 机内 notify_dispatch：计数交换 / rank·channel 前缀和 / pinned mapped 计数器握手
├── 10-deepep-v1-intranode-dispatch-kernel.md  # 机内 dispatch kernel：环形队列 / head-tail 流控 / send_head / release-acquire
├── 11-deepep-v1-intranode-combine-and-warp-roles.md # 机内 combine / warp 分工 / handle·cached notify / send_head 空洞编码
├── 12-deepep-v1-low-latency-dispatch-kernel.md # LL dispatch：定容槽 / finish 2×TAG / −n−1 / expert-major 打包
├── 13-deepep-v1-low-latency-dispatch-qa.md # LL dispatch 精读：条带 / staging / finish·count / 双重 idx
├── 14-deepep-v1-low-latency-combine-and-pack.md # LL 打包顺序 + combine 回程：row/slot/src_idx / layout / 加权
├── 15-deepep-v1-warp-block-queue-matrix.md # Normal×LL × dispatch/combine × intra/inter：warp·block·队列 + 中转数据模型
├── 16-deepep-v1-internode-dispatch-combine.md # Normal 跨机 dispatch/combine：双环 + WarpRole 走读
├── 17-deepep-v1-internode-deep-dive-qa.md # 跨机深挖：layout/meta/Sender/sync/combine/LL combine
├── 18-deepep-v1-ll-recv-hook-zero-sm.md # LL return_recv_hook：SEND/RECV 拆枪与「0 SM」重叠
├── 19-deepep-elect-one-shfl-lane0-hazard.md # elect_one_sync + shfl lane0 陷阱
├── 20-deepep-v2-buffer-coordinates-and-handle-arrays.md # V2 直连坐标 / handle 数组 / 寄信模型
├── 21-gpu-initiated-rdma-submission-dc-qp-sharing.md # payload / doorbell / WQE fetch / CQE / DCI / DCT / QP sharing
├── 22-gpu-initiated-communication-performance-cost-model.md # issue / proxy R-T-B / message rate / kernel·NIC 资源
├── 23-deepep-rank-major-vs-expert-major-dataflow.md # rank-major vs expert-major 端到端数据流对照卡
├── 24-deepep-v2-hybrid-scaleout-scaleup-dataflow.md # V2 hybrid：Scaleout+Scaleup 完整数据流
├── 25-deepep-v2-engram-fetch-rdma-get.md # V2 Engram：RDMA GET + defer/aggregate/doorbell
├── 26-deepep-v2-pp-send-recv-ring.md # V2 PP：环邻接 send/recv + inflight 槽
├── 27-deepep-ep-train-infer-and-backward-dual.md # EP 训练/推理边界 + 反传对偶
├── 28-deepep-eplb-logical-physical-expert-map.md # EPLB：逻辑/物理专家与框架 remap
├── 29-mok-moe-task-graph-and-grouped-gemm.md  # MoK：任务表 / CLC 抢活 / 专家行段映射
├── 30-mok-count-pad-schedule-dataflow.md      # MoK：count/pad/schedule 三阶段与行语义
├── 31-mok-dispatch-combine-direction.md       # MoK：谁发起 / pull vs push / 无冲突原因
├── 32-rdma-interview-questions.md             # RDMA 面试题库：基础 / 可靠性 / RoCE / verbs / 调优 / 排障
├── 33-rdma-six-layer-spine.md                 # RDMA 六层主线：L0 路径→L1 对象→L2 语义→L3 可靠→L4 网络→L5 工程
├── 33_rdma_cost_model.py                      # 可运行：线上时间 / 消息率上限 / Little's law / BDP / go-back-N 放大
├── 34-rdma-connection-state-ledger.md         # 连接状态账本：四段状态 / ICM vs 片上 cache / N* 拐点 / DC 切换摊销
├── 34_connection_state_ledger.py              # 可运行：RC·SRQ·XRC·DC 字节账本与交叉点
├── 35-rdma-congestion-control-loop.md         # 拥塞控制闭环：ECN/CNP/alpha、quanta、headroom 与 400G 代价
├── 35_congestion_control_loop.py              # 可运行：DCQCN 闭环模拟 + PFC 量化
├── 36-rdma-troubleshooting-decision-tree.md   # 排障判定树：三层证据 / 计数器增量 / wc.status 因果 / pause 占比
├── 36_diagnose.py                             # 可运行：观测 -> 排序假设 + 下一步命令
├── 37-rdma-gpudirect-degradation.md           # GPUDirect：两条权限 / 四条路径 / 退化判定与代价
├── 37_gpudirect_path.py                       # 可运行：P2P 判定 + 带宽与延迟账本
├── 38-verbs-program-walkthrough.md            # verbs 程序走读：资源树 / 三个 modify_qp / RNR 与 flush 序列
├── 38_minimal_rc.c                            # 完整 RC 收发程序（Linux + rdma-core）
├── 38_verbs_emulator.py                       # 可运行：QP 状态机 + 四种事故序列
├── 38_stub/                                   # 编译检查桩头文件（不可链接）
│   ├── infiniband/verbs.h
│   └── rdma/rdma_cma.h
├── 39-rdma-memory-registration-cost.md        # 注册成本账本：带宽税 vs 延迟税 / FRWR 交叉点 / key 池深度
├── 39_memory_registration_cost.py             # 可运行：reg_mr·FRWR·MW 成本与带宽上限
├── 40-rdma-collective-topology.md             # 集合通信与拓扑：量与步两轴 / SHARP 不省带宽 / EP 两难
├── 40_collective_topology_model.py            # 可运行：AllReduce 三实现 + rail 对齐概率 + MoE 数据量
├── 41-rdma-kubernetes-multitenancy.md         # K8s RDMA：VF/PD/P_Key 三层边界、memlock、GID、八项检查
├── 41_k8s_rdma_validator.py                   # 可运行：配置 -> 检查项 + 故障症状
├── 42-rdma-reliability-psn-window.md          # L3 定量：go-back-N 放大、ack timeout、RNR 上界
├── 42_psn_window_sim.py                       # 可运行：丢包 trace + 放大系数 + 超时取舍
├── 43-rdma-l2-remaining-semantics.md          # L2 剩余语义：MTU/inline/imm/atomic/UD/fence 各买什么
├── 43_l2_semantics_cost.py                    # 可运行：MTU 瓶颈切换 + inline/imm/atomic 成本对比
├── 44-rdma-flow-control-backpressure.md       # 流控与背压：WRITE 零背压 = 正确性问题 / 四层分工
├── 44_flow_control_backpressure.py            # 可运行：无流控覆盖量 + 缓冲需求 + credit 限速
├── 45-rdma-vs-dpdk-and-routing.md             # 选型对比：CPU 花在谁身上 / ECMP 热点 / 喷洒乱序
├── 45_rdma_vs_dpdk_and_routing.py             # 可运行：cycles 账本 + ECMP 泊松 + 乱序率 + 放大
├── 46-rdma-performance-capacity-planning.md   # 性能建模：四个上限取最小 / 延迟拆解 / 深度反推
├── 46_perf_capacity_planner.py                # 可运行：有效带宽曲线 + 消息率提升 + 瓶颈判定
├── 47-rdma-rpc-kv-design.md                   # 端到端设计：RPC 并发 / 单边 READ / rkey 窗口 / credit
├── 47_rpc_kv_design_sim.py                    # 可运行：M/M/W 排队 + 三条路径账本 + 隔离内存
├── 48-fused-comm-producer-nvshmem-quiet-signal.md # 通算融合 Producer 通信 / NVSHMEM / quiet·signal
├── 49-green-context-cooperative-cluster-residency.md # Green Context SM 划分 / Coop Launch / 窗口驻留
├── 50-nvshmem-put-get-quiet-signal-example.md # put / get / quiet / signal 完整例子
├── 51-rail-optimized-topology-rails.md        # rail 是按 GPU 编号对齐的通路；同 rail 走 leaf，跨 rail 经 spine
├── 51_rail_path.py                            # 可运行：按源/目标 GPU 编号打印 rail 路径
├── 52-comm-compute-overlap-zhihu-ch1-interview.md # 通算 overlap 知乎第一章精读 + PD-KV/MoE 面试题
├── 53-nvidia-senior-operator-interview-themes.md # 高级算子面试主题：3DGS / Orin TRT / FA·EAGLE / MoE·vLLM
├── 54-deepep-ar-flag-ordering.md              # DeepEP：AR 同 QP 乱序、flag-before-data、fence 多 1 RTT
└── verify_rdma_series.py                      # 验收：33-47 小节齐备 + 链接有效 + 脚本可跑 + 有提交
```

```
inference-scheduling/
├── README.md
├── 01-vllm-v1-token-budget-and-spec-slots.md # 两本预算账、per-request draft slot、数值 trace
├── 02-sglang-dp-attention-prefill-delayer.md # DP attention 混合 P/D、collective 同步、有界 prefill 延迟
├── 03-tensorrt-llm-generation-first-and-mixed-batch.md # generation-first 与 chunked prefill 混批
├── 04-tensorrt-llm-kv-cache-preemption.md # suspend、recompute、self-evict 阶梯
├── 05-tensorrt-llm-ep-eplb-and-dispatch-layout.md # logical expert → physical slot 与 dispatch
├── 06-kv-preemption-requester-vs-victim.md   # requester 与 victim 的跨框架策略差异
├── 07-compositional-inference-cluster-simulator.md # PD、分层 KV、路由策略与离散事件仿真
├── 08-pdscope-prefill-decode-moe-offload.md # 单机 MoE 专家 offload、分相预测、跨层调度与异步 I/O
├── 09-impress-importance-aware-prefix-kv.md # SSD 前缀 KV、probe head、Jaccard、KV 重排与 score 缓存
├── 10-mepic-exact-vs-approximate-kv-reuse.md # 位置无关 KV、首 block 重算、共享 tail 与精确性边界
├── 11-pd-resource-allocation-and-simulator.md # P/D 容量公式、有效吞吐、整数配置与离散事件仿真
├── 12-kvstream-multitier-kv-retrieval.md # NVMe/PFS 聚合带宽、完成驱动 I/O 与 TTFT 边界
├── 13-attention-backend-kv-layout-map.md # NHD/HND/LHBNC、roofline 判据、spec-decode 分派与四家 kernel
├── 14-moe-decode-batch1.md # B=1 MoE decode 的字节、GEMV、CUDA Graph 与小并发并行
└── examples/
    ├── vllm_v1_token_budget.py              # CPU 可运行预算模拟
    ├── sglang_dp_prefill_delayer.py         # CPU 可运行 DP attention 调度模拟
    ├── tensorrt_llm_generation_first_budget.py
    ├── tensorrt_llm_preemption_ladder.py
    ├── tensorrt_llm_eplb_dispatch.py
    ├── kv_preemption_victim_policy.py       # 六个 victim policy trace
    ├── pd_capacity_simulator.py             # P/D 队列、batch、KV transfer 与 SLO 仿真
    ├── impress_importance_tiering.py        # IMPRESS 决策与重排 trace
    ├── mepic_position_independent_kv.py     # MEPIC 精确性边界与 block 占用 trace
    ├── kvstream_multitier_retrieval.py      # 固定切分与完成驱动多级 KV 读取
    ├── attention_backend_layout_map.py      # 布局 stride/分段数、强度与 ridge、backend 对照 + --scan
    └── moe_decode_batch1_bytes.py           # B=1 MoE decode 一层专家权重字节
```

```
speculative-decoding/
├── 01-gpu-vs-lpu-sram.md   # verify(K)≪K×decode(1)；大 SRAM/低算力为何吃不满收益
├── 02-dflash-cache-window-and-block-visibility.md # SWA 窗口、DFlash cache 和 block 内 query 可见性
├── 03-dflash2-candidate-path-selection.md # Top-K 候选、相邻边打分与轻量贪心路径选择；非标准 beam search
└── 04-dhisparse-draft-kv-and-verification-staging.md # draft KV ring、target tail、hot cache 与验证 overflow arena
```

```
heterogeneous-inference/
├── README.md
├── 01-sqd-subquadratic-disaggregation.md # SQD：quadratic/subquadratic 切分、roofline、常驻容量与跨芯片预取
└── 02-aflex-disaggregated-frequency-scaling.md # AFlex：PA/PF/DA/DF 独立频率域、两级控制与动态 micro-batch
```

```
torch_compile/
├── 01-dynamo-and-fx.md           # Dynamo 调用过程；FX；Script/LazyTensor 对照
├── 02-aot-autograd.md            # AOTAutograd：joint 图、Proxy 四步追踪、反向捕获、partition
├── 03-dispatcher-and-modes.md    # DispatchKey / Mode / TLS / 拦截边界 / AOT 衔接
├── 04-make-fx-internals.md       # make_fx 记账循环；Proxy vs Node；不存 edges；args 不收真值
└── code/
    └── mini_make_fx.py           # 400 行可运行 mini make_fx，11 个 demo 逐条验证本文结论
```

```
models/
├── deepseek_v4/
│   ├── architecture.md   # DeepSeek-V4：MQA / CSA / HCA、MoE、mHC
│   ├── mhc.md            # mHC（流形约束超连接）详解与伪代码
│   └── mqa.md            # MQA / Attention Layer 详解
├── deepseek-v4.1-flash/
│   ├── architecture.md            # CED + CSA2 主干
│   ├── structure-walkthrough.md   # 40 层会话总图：mHC / Engram / Index / SWA replay
│   ├── extensions.md              # 视觉 / Engram / DSpark / FP4 / 层级 Indexer
│   ├── swa-bounded-replay.md      # SWA 有界重放公式与代价
│   ├── mega-mhc.md                # Single-Pass / Mega-mHC 激活流量
│   ├── engram-prefetch.md         # Engram RDMA prefetch 时序
│   ├── hierarchical-indexer-topk.md # TopK/候选块选择：块 max→top-2048→16,384 位置掩码
│   ├── reference/                 # HF 结构对齐参考实现（随机初始化）
│   │   ├── config.py / modules.py / attention.py / model.py
│   │   ├── verify_structure.py
│   │   └── reference.md
│   ├── toy_v41_flash.py
│   ├── toy_extensions.py
│   ├── toy_swa_bounded_replay.py
│   ├── toy_mega_mhc.py
│   └── toy_engram_prefetch.py
├── deepinfer/
│   ├── architecture.md   # DeepInfer 执行骨架与 YOCO 跨层 KV source / consumer
│   ├── swa-bounded-replay.md # SWA 与主 KV 状态边界、重放窗口与近似来源
│   ├── zero-overhead-scheduling.md # CPU/GPU step 流水、开关默认值与 launch 边界
│   └── speculative-decoding.md # DFlash 草稿、target rejection sampling、confidence 动态验证长度
├── glm-5.3/
│   ├── architecture.md   # GLM-5.3 text-only：MLA + DSA + MoE
│   ├── mla.md            # MLA latent attention
│   └── dsa.md            # DSA 动态稀疏注意力
├── glm-5.3-flash/
│   ├── architecture.md            # GLM-5.3-Flash / Glm5Next：KDA / MLA / mHC
│   └── radix_linear_attention.md  # RadixLinearAttention / KDA gated delta
├── kimi-k3/
│   └── architecture.md   # Kimi-K3：MLA / KDA / MoE / AttnRes
├── qwen-3.8/
│   └── architecture.md   # Qwen3.8-2.4T-A95B：GDN + Gated GQA + MoE（无 QSA）
├── qwen3.8-flash-next/
│   ├── architecture.md   # Qwen3.8-Flash-Next 总览（Qwen4 预览）
│   ├── qsa.md            # Qwen Sparse Attention（c4 indexer → 稀疏 GQA）
│   └── ple.md            # N-gram / PLE（hash 查表、门控注入 HC）
├── mimo-v2.6-flash/
│   └── architecture.md   # MiMo-V2.6-Flash：多模态、SWA/GA、GQA、MoE、MTP
├── mimo-hysparse/
│   ├── block-sparse-attention.md # HySparse：Q'、Top-K KV block、SWA 双分支与 causal mask
│   └── block_gather_trace.py     # block gather、mask 与 SWA 交集的可运行 trace
├── mimo-mimimo/
│   └── architecture.md   # MiMiMo：HySparse2 + expert-tied loop（~700B 研究）
├── hy4-preview/
│   └── architecture.md   # Hunyuan Hy4 Preview：Gated DSA + IndexCache、MoE、iHC
└── inkling-2-mini/
    ├── architecture.md   # Inkling 2 Mini 26.4B：6/12×3/6、24 份权重 48 次应用
    ├── looped-transformer.md # looped transformer 机制：族谱、设计空间、稳定器、AttnRes、成本模型
    ├── code/mini_looped.py   # 可运行 numpy 骨架：distinct / applications / weight touches 三本账
    └── code/attn_res_demo.py # 可运行：AttnRes 三种打分 + bank/prefix 记账 + 凸组合范数验证
```

## 昇腾 AI 编译器讲义

原课大纲 **全部条目** 均有对应课件（算能工具名 → ATC/GE/om）。入口与校对表：

- [ascend-ai-compiler/README.md](ascend-ai-compiler/README.md)
- [00-syllabus-checklist.md](ascend-ai-compiler/00-syllabus-checklist.md)
- [glossary.md](ascend-ai-compiler/glossary.md)（缩写英中对照）
- [19-onnx-graph-optimization-and-mlir.md](ascend-ai-compiler/19-onnx-graph-optimization-and-mlir.md)（ONNX graph pass、MLIR 分层与 round-trip 边界）
- [20-aicore-internals.md](ascend-ai-compiler/20-aicore-internals.md)（AIC / AIV、L1、L0A/L0B/L0C、Scalar、MTE 与 FixPipe）

| 阶段 | 内容 |
|---|---|
| 基础 | C++ 基石、编译器概论、MLIR Dialect/Pass、Lab1 |
| 硬件环境 | 昇腾存储层次、AI Core 内部结构、CANN 环境、Lab2 ResNet50 |
| CANN | 工作流、Parser、GE、AOE/内存调度、Lab3 ONNX→om |
| 量化性能 | INT8、校准、Lab4、Profiling |
| CV / LLM | YOLO+Stream、Attention、KV、Qwen、Lab5/6 |
| 求职 | 岗位与面试题方向 |

## AscendC（CPU 孪生）

与讲义里的 CANN 部署互补：这里练 **自定义算子** 的 CPU 域调试（无 NPU 也可），并按工程目录读 Host 计划和 Device kernel。macOS 走 **Colima headless Docker**，容器内装 CANN Toolkit。

入口：[ascendc/README.md](ascendc/README.md)

| 项 | 说明 |
|---|---|
| 环境 | Colima + `ascendc-cpu-dev`；`source /usr/local/Ascend/cann/set_env.sh`（CANN 9.x） |
| 示例 | [`examples/add_custom`](ascendc/examples/add_custom/)：`bash run.sh -r cpu -v Ascend910B1` |
| 工程阅读 | [01 · MseLoss 自定义算子工程](ascendc/01-mse-loss-custom-op-reading.md)：`op_host` / `op_kernel`、tilingKey、workspace、双缓冲 |
| CPU 复算 | [`ascendc/code/mse_loss_trace.py`](ascendc/code/mse_loss_trace.py) |
| 已验证 | aarch64 **9.2.0-beta.1** Toolkit + 910b-ops；CPU twin `max_abs_diff=0.0` |

注意：Toolkit **不能**在 macOS 原生安装；`.run` 放 `ascendc/docker/cann-packages/`（不入库）。

## 模型对照（速查）

| 目录 | 模型 | 主干注意力 | 残差 / 额外容量 | 备注 |
|---|---|---|---|---|
| `deepseek_v4/` | DeepSeek-V4 | MQA + CSA/HCA | **mHC** | 压缩稀疏检索 |
| `deepseek-v4.1-flash/` | DeepSeek-V4.1-Flash | **CSA2 + SWA**（CED） | **mHC** | 玩具 + 结构会话总图 + `reference/` 官方拓扑；552B / 8B·16B active |
| `deepinfer/` | DeepInfer / DeepSeek-V4.1-Flash runtime | YOCO 跨层 KV 共享 | CrossLayerRuntime | 离线执行骨架、source/consumer 映射 |
| `glm-5.3/` | GLM-5.3 text | **MLA + DSA** | 单流 | 与 Flash 不是同一套 |
| `glm-5.3-flash/` | GLM-5.3-Flash | **KDA + MLA**（hybrid） | **mHC** | `Glm5Next*` |
| `kimi-k3/` | Kimi-K3 | **KDA + MLA** | **AttnRes** | 对称 KDA 等 |
| `qwen-3.8/` | Qwen3.8-2.4T-A95B | **GDN + Gated GQA** | 单流 | **无 QSA / 无 PLE** |
| `qwen3.8-flash-next/` | Qwen3.8-Flash-Next | **GDN + QSA** | **HC 4 路 + PLE ~51B** | `qwen4_exp`；≠ 旧 Qwen3-Next-80B |
| `mimo-v2.6-flash/` | MiMo-V2.6-Flash | **SWA + GA** | Sparse MoE，309B / 15B active | 原生文本、图像、视频、音频；带 MTP |
| `mimo-mimimo/` | MiMiMo（研究） | **HySparse2 + expert-tied loop** | ~700B / ~24B active | L2–23 再跑一遍，只共享 experts；无公开权重 |
| `hy4-preview/` | Hunyuan Hy4 Preview | **Gated DSA + IndexCache** | **iHC 4 路** | 770B / 49B active；256 routed + 1 shared；带 MTP |
| `inkling-2-mini/` | Inkling 2 Mini | **GQA 24:8，local:global = 5:1** | **深度残差 AttnRes + 跨 pass 门控** | 26.4B / 3.4B active；**24 份权重跑 48 次应用**；1M 上下文 |

易混：

- **Qwen3.8** ≠ Qwen3-**8B** dense；本仓是 **2.4T-A95B** MoE。
- **Qwen3.8-Flash-Next** ≠ 旧 `Qwen3-Next-80B-A3B`；是 Qwen4 架构预览。
- **GLM-5.3**（MLA+DSA text）≠ **GLM-5.3-Flash**（KDA hybrid + mHC）。
- **MiMo 的 GA/SWA 与 GQA 是不同概念**：前两者描述注意力范围，GQA 描述 Q/KV 头分组；两种注意力都使用 GQA。
- **Hy4 的 `num_key_value_heads=8` 不表示普通 GQA**：MLA 会把 KV latent 展开到 64 个 attention heads；实际复用方式以 `HYV4Config.__post_init__` 和模型实现为准。
- **Hy4 的 iHC 不等于 mHC**：iHC 固定 \(H_{\text{res}}=I_4\)，删除 mHC 的动态 `comb` 与 Sinkhorn。
- **Inkling 2 Mini 的「48 层」不是 48 层网络**：24 份权重，中间 12 层跑 3 遍（6 + 12×3 + 6 = 48 次应用）；省参数、不省算力、也不省 KV。

## 专题索引

按机制跨模型跳转：

| 主题 | 文档 |
|---|---|
| CUDA Graph / memory-saver / SGLang Runner | [01](cuda-graph/01-basics-and-memory-saver.md)、[02](cuda-graph/02-sglang-cudagraph-vs-inductor-trees.md)、[03 · 几种外壳与 VMM](cuda-graph/03-flavors-vmm-and-hijack.md)、[04 · VMM 与 NVSHMEM](cuda-graph/04-vmm-scope-and-nvshmem.md) |
| GPU 通信提交 / Proxy / GDAKI / GPI | [communication/01](communication/01-proxy-gdaki-gpi.md) |
| MoE 训练 / MoK / pull-push / buffer | [communication/02](communication/02-mok-scheduling-and-buffers.md) |
| MoK megakernel / 任务表 / CLC 抢活 / 专家行段映射 | [communication/29](communication/29-mok-moe-task-graph-and-grouped-gemm.md) |
| 通算融合 Producer 通信 / NVSHMEM / quiet 与 signal | [communication/48](communication/48-fused-comm-producer-nvshmem-quiet-signal.md) |
| NVSHMEM put / get / quiet / signal 完整例子 | [communication/50](communication/50-nvshmem-put-get-quiet-signal-example.md) |
| rail-optimized 拓扑里的 rail、同 rail 与跨 rail 路径 | [communication/51](communication/51-rail-optimized-topology-rails.md) |
| Green Context SM 划分 / cooperative launch / 通信窗口驻留 / cluster 与 GPC | [communication/49](communication/49-green-context-cooperative-cluster-residency.md) |
| 通算 overlap 知乎第一章 / Warp Specialization / Device API / SM 饱和 / 面试题 | [communication/52](communication/52-comm-compute-overlap-zhihu-ch1-interview.md) |
| 高级算子面试主题 / 3DGS / Orin TRT / FA·EAGLE / MoE·vLLM / 寒武纪→NVIDIA | [communication/53](communication/53-nvidia-senior-operator-interview-themes.md) |
| DeepEP AR 乱序 / flag-before-data / atomic fence 多 1 RTT | [communication/54](communication/54-deepep-ar-flag-ordering.md) |
| MoK count·pad·schedule / 交错排位 / 行语义三次变化 | [communication/30](communication/30-mok-count-pad-schedule-dataflow.md) |
| MoK dispatch·combine 方向 / pull vs push / 写冲突消除 | [communication/31](communication/31-mok-dispatch-combine-direction.md) |
| RDMA 面试题 / kernel bypass·MR·QP 状态机·PFC·DCQCN·排障 | [communication/32](communication/32-rdma-interview-questions.md) |
| RDMA 六层主线 / 路径→对象→语义→可靠性→网络→工程 / 54 题定位 | [communication/33](communication/33-rdma-six-layer-spine.md) |
| RDMA 连接状态账本 / RC·SRQ·XRC·DC / ICM 与片上 cache / N* 拐点 | [communication/34](communication/34-rdma-connection-state-ledger.md) |
| RDMA 拥塞控制闭环 / ECN·CNP·alpha / PFC quanta 与 headroom | [communication/35](communication/35-rdma-congestion-control-loop.md) |
| RDMA 排障判定树 / 三层证据 / wc.status 因果 / pause 占比 | [communication/36](communication/36-rdma-troubleshooting-decision-tree.md) |
| GPUDirect 退化 / 两条 P2P 权限 / ACS 与 bounce 代价 | [communication/37](communication/37-rdma-gpudirect-degradation.md) |
| verbs 程序走读 / 资源树 / modify_qp / RNR 与 flush | [communication/38](communication/38-verbs-program-walkthrough.md) |
| 注册成本 / 带宽税 / FRWR 与 MW / key 池深度 | [communication/39](communication/39-rdma-memory-registration-cost.md) |
| 集合通信 / SHARP 不省带宽 / rail 对齐 / EP 两难 | [communication/40](communication/40-rdma-collective-topology.md) |
| K8s 多租户 / VF·PD·P_Key 三层边界 / memlock 与 GID | [communication/41](communication/41-rdma-kubernetes-multitenancy.md) |
| 可靠性定量 / go-back-N 放大 / ack timeout / RNR 上界 | [communication/42](communication/42-rdma-reliability-psn-window.md) |
| L2 剩余语义 / MTU 与 pps / inline / imm / atomic / UD | [communication/43](communication/43-rdma-l2-remaining-semantics.md) |
| 流控与背压 / WRITE 覆盖 / 缓冲 vs 限速 / 四层分工 | [communication/44](communication/44-rdma-flow-control-backpressure.md) |
| RDMA vs DPDK / ECMP 热点 / 按包喷洒的乱序代价 | [communication/45](communication/45-rdma-vs-dpdk-and-routing.md) |
| 性能建模 / 四个上限 / 延迟拆解 / 深度反推 | [communication/46](communication/46-rdma-performance-capacity-planning.md) |
| 端到端设计 / RPC 并发 / 单边 READ / rkey 窗口 / PUT credit | [communication/47](communication/47-rdma-rpc-kv-design.md) |
| 小消息 collective / Sentinel / credit / SHARP / LL128 | [communication/03](communication/03-low-latency-collectives-and-synchronization.md) |
| DeepEP V1 normal / MoE EP dispatch / combine | [communication/04](communication/04-deepep-v1-normal-dataflow.md) |
| DeepEP V1 low-latency / expert-major dispatch / weighted combine | [communication/05](communication/05-deepep-v1-low-latency-dataflow.md) |
| DeepEP V1 normal vs low-latency / 完整端到端数据流 | [communication/06](communication/06-deepep-v1-normal-and-low-latency-dataflow.md) |
| DeepEP V1 get_dispatch_layout kernel / block 分工 / token-rank 去重 | [communication/07](communication/07-deepep-v1-get-dispatch-layout-kernel.md) |
| DeepEP V1 barrier_block / 跨 GPU barrier / system scope 原子操作 | [communication/08](communication/08-deepep-v1-barrier-block.md) |
| DeepEP V1 notify_dispatch / rank_prefix_matrix / channel_prefix_matrix / pinned mapped 内存 | [communication/09](communication/09-deepep-v1-notify-dispatch.md) |
| DeepEP V1 intranode dispatch kernel / 环形队列 / head-tail 流控 / named barrier | [communication/10](communication/10-deepep-v1-intranode-dispatch-kernel.md) |
| DeepEP V1 combine / warp 分工 / handle·cached notify / send_head 空洞 | [communication/11](communication/11-deepep-v1-intranode-combine-and-warp-roles.md) |
| DeepEP V1 LL dispatch / 定容槽 / finish 协议 / expert-major 打包 | [communication/12](communication/12-deepep-v1-low-latency-dispatch-kernel.md) |
| DeepEP V1 LL dispatch 精读问答 / staging·finish·count | [communication/13](communication/13-deepep-v1-low-latency-dispatch-qa.md) |
| DeepEP V1 LL combine / expert-major 打包回程 / src_idx | [communication/14](communication/14-deepep-v1-low-latency-combine-and-pack.md) |
| DeepEP V1 warp·block·队列对照 / 中转数据模型 | [communication/15](communication/15-deepep-v1-warp-block-queue-matrix.md) |
| DeepEP V1 跨机 dispatch·combine / 双环 WarpRole | [communication/16](communication/16-deepep-v1-internode-dispatch-combine.md) |
| DeepEP V1 跨机深挖 / layout·meta·Sender·sync·combine | [communication/17](communication/17-deepep-v1-internode-deep-dive-qa.md) |
| DeepEP V1 LL recv hook / 「0 SM」重叠 | [communication/18](communication/18-deepep-v1-ll-recv-hook-zero-sm.md) |
| GPU-initiated RDMA / doorbell / WQE fetch / CQE / DC / QP sharing | [communication/21](communication/21-gpu-initiated-rdma-submission-dc-qp-sharing.md) |
| GPU-initiated 通信成本 / ordering / proxy / message rate / kernel·NIC 资源 | [communication/22](communication/22-gpu-initiated-communication-performance-cost-model.md) |
| vLLM V1 token budget / running-first / 投机 draft slot | [inference-scheduling/01](inference-scheduling/01-vllm-v1-token-budget-and-spec-slots.md) |
| SGLang DP attention / prefill delayer / MLP·EP collective | [inference-scheduling/02](inference-scheduling/02-sglang-dp-attention-prefill-delayer.md) |
| TensorRT-LLM generation-first / chunked prefill / PD batch 边界 | [inference-scheduling/03](inference-scheduling/03-tensorrt-llm-generation-first-and-mixed-batch.md) |
| TensorRT-LLM KV 压力 / suspend / recompute / self-evict | [inference-scheduling/04](inference-scheduling/04-tensorrt-llm-kv-cache-preemption.md) |
| TensorRT-LLM EP/EPLB / logical expert → physical slot | [inference-scheduling/05](inference-scheduling/05-tensorrt-llm-ep-eplb-and-dispatch-layout.md) |
| KV 抢占 / requester vs victim / FCFS·priority·length·GNE | [inference-scheduling/06](inference-scheduling/06-kv-preemption-requester-vs-victim.md) |
| LLM 推理集群 / 分层 KV / PD 仿真 / 1P-1D 标定复用 | [inference-scheduling/07](inference-scheduling/07-compositional-inference-cluster-simulator.md) |
| MoE 专家 offload / prefill-decode 跷跷板 / PhasePer·AdaptSched / PCIe 异步搬运 | [inference-scheduling/08](inference-scheduling/08-pdscope-prefill-decode-moe-offload.md) |
| SSD 前缀 KV / probe head / Jaccard 门控 / KV reorder / score cache | [inference-scheduling/09](inference-scheduling/09-impress-importance-aware-prefix-kv.md) |
| 位置无关 KV / 首 block 重算 / 共享 tail / MEPIC 精确性边界 | [inference-scheduling/10](inference-scheduling/10-mepic-exact-vs-approximate-kv-reuse.md) |
| P/D 资源分配 / 有效 Prefill 吞吐 / 整数配置 / 离散事件仿真 | [inference-scheduling/11](inference-scheduling/11-pd-resource-allocation-and-simulator.md) |
| KVStream / NVMe+PFS 聚合带宽 / 完成驱动 I/O 池 / 写放大与 TTFT 边界 | [inference-scheduling/12](inference-scheduling/12-kvstream-multitier-kv-retrieval.md) |
| KV 布局 NHD·HND·LHBNC / stride 分段 / roofline / spec-decode 分派 / XQA·trtllm-gen·aiter·hpc / 推荐配置 | [inference-scheduling/13](inference-scheduling/13-attention-backend-kv-layout-map.md) |
| B=1 MoE decode 的字节、GEMV、CUDA Graph 与小并发并行 | [inference-scheduling/14](inference-scheduling/14-moe-decode-batch1.md) |
| 投机解码（GPU vs LPU） | [speculative-decoding/01](speculative-decoding/01-gpu-vs-lpu-sram.md) |
| DFlash cache 窗口、draft block query 数与因果可见性 | [speculative-decoding/02](speculative-decoding/02-dflash-cache-window-and-block-visibility.md) |
| DFlash 2 候选路径选择、相邻边打分与轻量贪心 | [speculative-decoding/03](speculative-decoding/03-dflash2-candidate-path-selection.md) |
| Adaptive DHiSparse / draft KV ring / verification staging | [speculative-decoding/04](speculative-decoding/04-dhisparse-draft-kv-and-verification-staging.md) |
| 异构推理 / SQD / quadratic–subquadratic 切分 / top-k KV 预取 | [heterogeneous-inference/01](heterogeneous-inference/01-sqd-subquadratic-disaggregation.md) |
| 异构推理 / AFD / AFlex / 独立频率域 / 分级 DVFS / 每 token 能耗 | [heterogeneous-inference/02](heterogeneous-inference/02-aflex-disaggregated-frequency-scaling.md) |
| 算子开发 / Triton `for` 循环、分块与累加 | [operators/01-triton-for-loops.md](operators/01-triton-for-loops.md)；[算子目录](operators/README.md) |
| 算子开发 / Triton blocked GEMM 与 K-loop | [operators/02-triton-matmul-blocked-kernel.md](operators/02-triton-matmul-blocked-kernel.md)；[算子目录](operators/README.md) |
| 算子开发 / Triton low-memory dropout 与 seeded PRNG | [operators/03-triton-low-memory-dropout.md](operators/03-triton-low-memory-dropout.md)；[算子目录](operators/README.md) |
| 算子开发 / Triton type promotion | [operators/04-triton-type-promotion.md](operators/04-triton-type-promotion.md)；[算子目录](operators/README.md) |
| 算子开发 / Triton broadcasting 与 chained comparisons | [operators/05-triton-broadcasting-and-chained-comparisons.md](operators/05-triton-broadcasting-and-chained-comparisons.md)；[算子目录](operators/README.md) |
| 算子开发 / Triton 与 NumPy/Python 语义差异 | [operators/06-triton-differences-from-numpy.md](operators/06-triton-differences-from-numpy.md)；[算子目录](operators/README.md) |
| 算子开发 / Gluon 编程模型与 layouts | [operators/07-triton-gluon-programming-model-and-layouts.md](operators/07-triton-gluon-programming-model-and-layouts.md)；[算子目录](operators/README.md) |
| 算子开发 / Gluon async copy、TMA 与流水线 | [operators/08-triton-gluon-async-tma-and-pipelining.md](operators/08-triton-gluon-async-tma-and-pipelining.md)；[算子目录](operators/README.md) |
| 算子开发 / Gluon WGMMA、TMEM 与 tcgen05 | [operators/09-triton-gluon-wgmma-and-tcgen05.md](operators/09-triton-gluon-wgmma-and-tcgen05.md)；[算子目录](operators/README.md) |
| 算子开发 / Gluon persistent kernel 与 warp specialization | [operators/10-triton-gluon-persistent-warp-specialization.md](operators/10-triton-gluon-persistent-warp-specialization.md)；[算子目录](operators/README.md) |
| 算子开发 / Gluon Blackwell 数据流与卷积 | [operators/11-triton-gluon-blackwell-dataflow-and-convolution.md](operators/11-triton-gluon-blackwell-dataflow-and-convolution.md)；[算子目录](operators/README.md) |
| 算子开发 / Gluon CGA、multicast、2CTA 与 capstone GEMM | [operators/12-triton-gluon-multicta-and-capstone.md](operators/12-triton-gluon-multicta-and-capstone.md)；[算子目录](operators/README.md) |
| 算子开发 / FlashMLA sparse decode、paged quantized KV 与 split-KV softmax merge | [operators/13-flashmla-sparse-attention-reading-guide.md](operators/13-flashmla-sparse-attention-reading-guide.md)；[可运行 CPU 数学示例](operators/code/flashmla/sparse_attention_split_merge.py) |
| 算子开发 / FlashKDA KDA 递归、chunk 三角系统、K1/K2，以及忘／改／读与分块 6 步公式 | [operators/14-flashkda-kda-dataflow-reading-guide.md](operators/14-flashkda-kda-dataflow-reading-guide.md) |
| 算子开发 / DeepSelect 阈值筛选式精确 TopK、动态 pivot 与反向最小 TopK | [operators/15-deepselect-threshold-topk.md](operators/15-deepselect-threshold-topk.md)；[可运行 CPU trace](operators/code/deepselect_threshold_demo.py) |
| 算子开发 / 官方 FlashAttention varlen、ragged prefill 与 paged KV decode | [operators/16-official-flash-attention-varlen-paged.md](operators/16-official-flash-attention-varlen-paged.md)；[可运行 CPU layout trace](operators/code/flash_attention/varlen_paged_layout_demo.py) |
| 算子开发 / CUDA 算子分析方法论：分类、roofline、下标三分法、tile 反推、`__launch_bounds__`、填零与负载均衡 | [operators/17-cuda-operator-analysis-methodology.md](operators/17-cuda-operator-analysis-methodology.md)；[GELU kernel](operators/code/cuda/gelu_erf.cu)、[MoE dW kernel](operators/code/cuda/moe_expert_dw.cu) |
| 算子开发 / Muon 单步更新：奇异值标量映射、波量化模型、SYRK 与对拍分层 | [operators/18-muon-newton-schulz-update.md](operators/18-muon-newton-schulz-update.md)；[已对拍的内核](operators/code/muon/muon.cu)、[SYRK 优化版](operators/code/muon/muon_opt.cu)、[对拍脚本](operators/code/muon/muon_reference_check.py)、[两版计时](operators/code/muon/bench_muon.py) |
| 算子开发 / OLS 最小二乘：正规方程、单 kernel GJ 求解、`κ²·ε` 判据与不开 GPU 的索引仿真 | [operators/19-ols-least-squares.md](operators/19-ols-least-squares.md)；[单 kernel 求解](operators/code/cuda/ols.cu)、[索引仿真](operators/code/cuda/ols_emul.py)、[T4 对拍](operators/code/cuda/ols_check.py)、[GJ 数学验证](operators/code/cuda/ols_math_check.py) |
| 算子面试 / SM 四分区、CUDA Core、Tensor Core、Register File 与 occupancy 容量账 | [operators/21-interview-sm-structure.md](operators/21-interview-sm-structure.md)；[occupancy 脚本](operators/code/cuda/sm_occupancy_budget.py) |
| 算子面试 / H100、H200 与 B200 的 die、GPC、L2、HBM 排布 | [operators/22-interview-h-b-chip-floorplan.md](operators/22-interview-h-b-chip-floorplan.md)；[层次计数](operators/code/cuda/chip_floorplan_counts.py) |
| 算子面试 / GPC 与 TPC 的包含关系、硬件内容和 cluster 放置范围 | [operators/23-interview-gpc-vs-tpc.md](operators/23-interview-gpc-vs-tpc.md)；[范围计数](operators/code/cuda/gpc_tpc_scope.py) |
| AscendC CPU 孪生 / Colima | [ascendc/README.md](ascendc/README.md)、[add_custom](ascendc/examples/add_custom/) |
| AscendC 自定义算子工程 / Host·Kernel·tiling·workspace | [ascendc/01](ascendc/01-mse-loss-custom-op-reading.md)；[CPU 复算](ascendc/code/mse_loss_trace.py) |
| MLC / TVM / TensorIR / Tensorization | [mlc-tvm/README.md](mlc-tvm/README.md) |
| MLIR / Operation 树 / Toy Dialect / Pass | [mlir-tutorial/README.md](mlir-tutorial/README.md) |
| GPU layout / Tensor Core / WGMMA / TMEM | [modern-gpu-programming-for-mlsys/README.md](modern-gpu-programming-for-mlsys/README.md) |
| CUDA kernel launch / PDL / Dynamic Parallelism | [24-kernel-launch-pdl-and-dynamic-parallelism.md](modern-gpu-programming-for-mlsys/24-kernel-launch-pdl-and-dynamic-parallelism.md) |
| Blackwell 双 die L2 / mbarrier 与 `__syncwarp` 范围 | [25-blackwell-dual-die-l2-and-mbarrier-scope.md](modern-gpu-programming-for-mlsys/25-blackwell-dual-die-l2-and-mbarrier-scope.md) |
| LLM 量化 / W4A8KV4 / QoQ / KV4 / SmoothAttention | [quantization/01-qoq-w4a8kv4.md](quantization/01-qoq-w4a8kv4.md) |
| torch.compile / Dynamo / FX / AOTAutograd / Dispatcher / make_fx | [01](torch_compile/01-dynamo-and-fx.md)、[02](torch_compile/02-aot-autograd.md)、[03 · Dispatcher/Mode](torch_compile/03-dispatcher-and-modes.md)、[04 · make_fx 内部](torch_compile/04-make-fx-internals.md) |
| PyTorch 训练：autograd / TP-SP-DP-EP / 数据随机性 / SLURM | [training/README.md](training/README.md) |
| MLA | [glm-5.3/mla.md](models/glm-5.3/mla.md)、[glm-5.3-flash/architecture.md](models/glm-5.3-flash/architecture.md)、[kimi-k3/architecture.md](models/kimi-k3/architecture.md) |
| DSA（token/KPool 稀疏） | [glm-5.3/dsa.md](models/glm-5.3/dsa.md) |
| Gated DSA / IndexCache / iHC | [hy4-preview/architecture.md](models/hy4-preview/architecture.md) |
| QSA（block 粗选 → token 展开） | [qwen3.8-flash-next/qsa.md](models/qwen3.8-flash-next/qsa.md) |
| Linear / gated delta（KDA / GDN / Radix） | [glm-5.3-flash/radix_linear_attention.md](models/glm-5.3-flash/radix_linear_attention.md)、[qwen-3.8/architecture.md](models/qwen-3.8/architecture.md)、[kimi-k3/architecture.md](models/kimi-k3/architecture.md) |
| mHC / HC / Gated Residual | [deepseek_v4/mhc.md](models/deepseek_v4/mhc.md)、[qwen3.8-flash-next/architecture.md](models/qwen3.8-flash-next/architecture.md)（HC；无 Sinkhorn） |
| AttnRes | [kimi-k3/architecture.md](models/kimi-k3/architecture.md)、[inkling-2-mini/architecture.md](models/inkling-2-mini/architecture.md)（深度残差：4 block × 6 层，读 token emb + earlier block sums） |
| Looped / 层复用 / 循环深度 | [inkling-2-mini/looped-transformer.md](models/inkling-2-mini/looped-transformer.md)（UT·DEQ·ALBERT·Ouro 对照、设计四问、稳定器清单、成本模型） |
| PLE / N-gram embedding | [qwen3.8-flash-next/ple.md](models/qwen3.8-flash-next/ple.md) |
| MQA / CSA / HCA | [deepseek_v4/mqa.md](models/deepseek_v4/mqa.md)、[deepseek_v4/architecture.md](models/deepseek_v4/architecture.md) |
| MiMo-V2.6-Flash / SWA / GA / MTP | [mimo-v2.6-flash/architecture.md](models/mimo-v2.6-flash/architecture.md) |

---

## MLC / TVM

围绕 MLC 课程 notebook 与 TVMScript / TensorIR 调度展开。当前已落盘：

| 文档 | 内容 |
|---|---|
| [01-tensor-program-abstraction.md](mlc-tvm/01-tensor-program-abstraction.md) | Tensor Expression、IRModule、Schedule、build/run |
| [02-tensorir-case-study.md](mlc-tvm/02-tensorir-case-study.md) | Buffer、循环、sblock、axis、函数属性与变换 |
| [03-end-to-end-model.md](mlc-tvm/03-end-to-end-model.md) | Relax 计算图、`call_tir`、DPS 与端到端执行 |

完整学习环境、API 差异和后续计划见 [mlc-tvm/README.md](mlc-tvm/README.md)。

## MLIR 实战系列

以手写 Toy Dialect 为主线，从 IR 结构走到 Pass、Pattern Rewrite 和 dialect conversion。第一课已通过本机 LLVM/MLIR 19.1.7 验证：

- [课程地图与版本说明](mlir-tutorial/README.md)
- [01 · Operation、Block 与 Region](mlir-tutorial/01-operation-tree.md)

## Modern GPU Programming for MLSys

围绕 GPU 数据布局、Tensor Core 数据路径、推理 kernel 与性能模型展开。
当前已落盘 01-24，教材正文 Parts I-IV 主线已收束：

```text
layout / named axes / replication / offset
shared memory swizzle
Ampere mma.sync / ldmatrix
warp tile / K pipeline / cp.async
Hopper WGMMA / Blackwell TMEM
tcgen05 / SFA/SFB / scale_vec
TMA tile copy / swizzle / pipeline / descriptor / mbarrier / bulk group
Blackwell tcgen05.mma / TMEM / commit + mbarrier / cta_group
Warp specialization / TMA producer / MMA consumer / writeback
tma2mma、mma2tma、mma2ld、ld2mma 四条 barrier 交接
Two-CTA cluster / CTA pair operand ownership
cooperative MMA / 256 x 256 output tile / cta_mask completion
m_st / n_st / n_st_epi 的三条地址生命周期
256-column epilogue 拆成两段 128-column 写回
cta_group::2 的 CTA pair 资源访问边界
cta_group::1, M=128 的直接 accumulator 映射
cta_group::1, M=64 的 Layout F
cta_group::2, M=256 的 CTA pair accumulator 切分
cta_group::2, M=128 dense A 的 Layout B
block-scaled MMA 的 SFA/SFB 跨 CTA pair 放置
tcgen05 指令之间的 scope / layout / completion 三层契约
chapter_tensor_cores 完成
TMEM allocation / deallocation 生命周期
tcgen05.alloc 的 warp-collective 语义
TMEM 地址可见性、allocation size 限制与 cta_group::2 契约
TMEM warpgroup Lane 访问窗口与 CTA allocation 边界
TMEM tcgen05.ld/st、shape/num、pack/unpack 与异步等待
chapter_tmem 完成
mbarrier 的 arrival、pending count 与 phase parity
phase 完成后进入下一轮，consumer 等待当前 round 的 parity
双 stage pipeline 中 stage barrier 与 phase_tma 的关系
threads 写 SMEM 后通过 fence.proxy.async 交接给 TMA
generic proxy 与 async proxy 的可见性边界
chapter_async_barriers 完成
静态 persistent scheduler 的 launch tail
worker 延迟启动与 tile 成本不均衡
CTA launch queue 与软件工作队列的区别
CLC 取消 pending launch 并接管 coordinate 的基本模型
clusterlaunchcontrol.try_cancel.async 的 16-byte response
CLC request 的 mbarrier arrival 与 complete-tx 完成条件
clusterlaunchcontrol.query_cancel 的 is_canceled 与 get_first_ctaid
多个 thread 提交 CLC request 时的 response 与 barrier 计数
CLC response 的 async-proxy 写入与 generic-proxy 读取
generic proxy 与 async proxy 的抽象含义
CLC response 的跨 proxy 读写顺序
mbarrier 完成通知与 proxy fence 的分工
在计算当前 tile 前提交 try_cancel
用当前 tile 计算隐藏 grid scheduler 延迟
先请求、再计算、最后等待的单请求软件流水
CLC 单 outstanding request 的 buffer / barrier 复用约束
静态 scheduler 在稳定、均匀、短 tile 场景中的优势
CLC 在 worker 启动与 tile 成本不确定时的收益
CLC 的 request / barrier / fence / query 额外开销
CLC 的 sm_100+ 硬件与编译目标边界
H100/H200 不支持 CLC，但支持 thread block cluster
把 CLC 封装为动态 tile scheduler，并保持 mainloop 不变
chapter_clc 完成
TIRx Scope / Layout / Dispatch
单 tile GEMM 的 A/B 与 D 数据路径
TIRx SMEMPool、mbarrier 与 TMEM 生命周期
chapter_intro_tirx 第一个单 tile GEMM Kernel
TIRx 编译、Executable 调用与 PyTorch 数值验证
chapter_intro_tirx 完成
TileLayout 的 S[...]、R[...] 与固定 offset
S[...] 的逻辑索引相关基础映射
R[...] 的逻辑索引无关物理副本
offset 的整体平移但不增加副本
apply() 只返回 D(x) + O
(1, 3)、shape [8, 16] 的 flatten、decompose 与坐标推导
chapter_tirx_layout_api 第一个知识点完成：S[...]、R[...] 与 offset
命名轴 laneid / warpid / m / TLane / TCol
不同 axis 是不同坐标空间，相同整数值不能直接合并
m 的语义由 buffer scope 决定，TLane / TCol 描述 TMEM 存储坐标
chapter_tirx_layout_api 第二个知识点完成：命名轴
apply() 的 logical + shape、linear、shard coordinate 三种入口
logical shape 决定 flatten，shard extents 决定 decompose
TileLayout 不保存 logical shape，同一个 (1, 3) 在不同 shape 下映射不同
单参数 apply(coord) 按 linear coordinate 处理
用三入口等价性分层定位 flatten、decompose 与 stride / axis 错误
chapter_tirx_layout_api 第三个知识点完成：apply() 输入形式
(2, 128, 112) accumulator layout 的两个 128 x 112 TMEM 区域
TLane 承载 128 个逻辑 M rows，TCol 覆盖 [0, 224)
TCol = 112 * a + col，非 2 的幂 extent 112 无需补齐
layout 只描述 TMEM 坐标，不负责 allocation、MMA 或 tcgen05.ld
chapter_tirx_layout_api 第四个知识点完成：TMEM accumulator layout
scale-factor atom 的 R[4 : 32@TLane] 在 TLane 上生成四份副本
副本偏移为 0、32、64、96，q=0 就是 base 本身
同一个 scale factor 位于四个 32-lane TMEM partition 的本地窗口
8-bit logical TCol s 打包到 hardware TCol s//4 和 byte s%4
layout.apply() 只返回 base，layout.replica 描述四份副本
chapter_tirx_layout_api 第五个知识点完成：scale-factor replication
tmem_datapath_layout 根据 datapath 返回 tcgen05.mma 的 TMEM row mapping
datapath=D 使用 rows=128，恒等映射 TLane=row
datapath=F 使用 rows=64，四个 16-row slab 分散到 Lane 0/32/64/96
F 的公式 TLane=32*(row//16)+row%16，不复制逻辑数据
F 只使用 64 条 active Lane，span TLane=112 来自最高 Lane 111
chapter_tirx_layout_api 第六个知识点完成：tmem_datapath_layout D/F
tcgen05_atom_layout 将 TMEM fragment 的搬运形状映射到线程寄存器
instr_shape 是 lane x bits 的 atom，tensor_shape 和 dtype 推导 .xN
16x128b 的 fp32 K=128 与 fp16 K=256 都使用 .x32
fp16 的两个相邻元素打包进一个 32-bit register 的低半和高半
chapter_tirx_layout_api 第七个知识点完成：tcgen05_atom_layout
wg_local_layout 把逻辑 row 映射到 tid_in_wg，把同一行的 columns 映射到局部 m
默认 rows=128 时，完整 warpgroup 的每个 thread 负责一行
warp 0/1/2/3 分别负责 rows 0..31 / 32..63 / 64..95 / 96..127
wg_local_layout(rows=128).shard 与 32x32b fp32 fragment 的 shard 相同
wg_local_layout 不校验 atom、不处理 dtype packing，也不执行 allocation 或 copy
rows=64 时只生成 tid_in_wg 0..63，剩下 64 个线程没有该 layout 的数据坐标
chapter_tirx_layout_api 第八个知识点完成：wg_local_layout
ComposeLayout 将 affine TileLayout 与 XOR swizzle 组合起来
M/B/S 是 bit count，不是 bytes
(8,64) fp16 的 128B swizzle 使用 M=B=S=3
low 不参与 XOR，保证连续 16-byte vector 保持成组
x=m>>M，source=(x>>S)&mask，x2=x^source，addr=(x2<<M)|low
(8,64)、i=5、j=0 的逐位路径为 320 -> 40 -> 5 -> 45 -> 360
同一路径的 bank 从 0 变为 20
j=0 时八行地址为 72*i，bank 为 0,4,8,...,28
无 swizzle 时八行都落 bank 0
chapter_tirx_layout_api 第九个知识点完成：ComposeLayout 与 shared-memory swizzle
GEMM 的 A(M,K) / B(N,K) / D(M,N) 约定
单 tile baseline 的 GMEM -> SMEM -> TMEM -> registers -> GMEM 数据路径
chapter_gemm_basics 第 1 个知识点完成：单 Tile Baseline
K-loop 按 BLK_K 切分 K，并用 accum=False / True 控制 TMEM 首轮覆写与后续累加
tcgen05.commit 关联异步 MMA 完成，mbarrier phase 每轮翻转
chapter_gemm_basics 第 2 个知识点完成：K-Loop 累加与 MMA barrier phase
spatial tiling 用 M/N 二维 grid 把输出切成多个 CTA-owned tiles
每个 CTA 以 m_st / n_st 选择 A/B rows 和 D columns，K-loop 与 spatial tiling 正交
chapter_gemm_basics 第 3 个知识点完成：空间 Tiling（Multi-CTA）
hgemm_v4 用单线程 TMA 替换 CTA 协作的 A/B load
mbarrier.arrive.expect_tx 同时登记 thread arrival 与 32768 transaction bytes
try_wait 等待 TMA A/B tiles 全部到达后才能启动 MMA
Step 4 仍立即等待 TMA，真正的 Load / Compute overlap 留到后续 pipeline
chapter_gemm_async 第 4 步完成：TMA Async Load
hgemm_v5 使用 PIPE_DEPTH=2 的双缓冲，并在 prologue 预取前两个 stages
stage = k % PIPE_DEPTH 控制 operand slot，k + PIPE_DEPTH 回填已释放 slot
每个 stage 有自己的 TMA barrier，phase_tma 在 ring wrap 时翻转
所有 K iterations 共用一个 TMEM accumulator 和 mma_bar，phase_mma 每轮翻转
回填前必须等待 MMA 完成，避免覆盖仍在读取的 operand stage
chapter_gemm_async 第 5 步完成：Software Pipeline（PIPE_DEPTH=2）
hgemm_v6 用固定数量的 persistent CTA 顺序处理多块 output tile
bx = T.cta_id([SM_COUNT]) 把二维 tile grid 改成一维 persistent worker grid
ClusterPersistentScheduler2D 统一生成 tile 坐标并按 l2_group_size 调整访问顺序
1024 块 output tile 分给 148 个 CTA：136 个处理 7 块，12 个处理 6 块
TMEM、SMEM allocation 和 barriers 在 CTA 生命周期内只初始化一次
K_TILES=64、PIPE_DEPTH=2 时 barrier completion 次数为偶数，块边界可安全重置 phase
chapter_gemm_async 第 6 步完成：Persistent Kernel + Tile Scheduler
```

第 21 章 `chapter_flash_attention` 已完成，新增内容包括：

```text
Q/K/V tile 分解与 online softmax 三状态
FA4 conditional rescaling、delta 与 acc_scale
S / P / O 的 TMEM layout 与分时复用
QK^T MMA、softmax、PV MMA 的完整数据路径
Warp 角色、register 分配与 barrier 分工
Q / K / V software pipeline 时间线
Correction、最终归一化与 epilogue
Causal mask、GQA packed Q rows 与 K/V 复用
Causal LPT tile scheduling 与 L2 swizzle
FP64 oracle、生产 reference 与 PyTorch SDPA 交叉验证
fp16 输入、fp32 累加、fp16 P、fp16 输出精度链
assert_close 的 atol / rtol 逐元素容差、注入错误与失败定位
完整可运行脚本：modern-gpu-programming-for-mlsys/code/flash_attention_reference_validation.py
arithmetic intensity、HBM / compute 双屋顶与 B200 ridge point
GEMM 理想全局模型与单个 CTA stage 的 AI 差异
materialized attention、Flash prefill 与 decode 的瓶颈分类
prefill 通常 compute-bound，单 token decode 通常 memory-bound
memory-bound 优先减少 HBM bytes，compute-bound 优先减少 Tensor Core 等待
完整可运行脚本：modern-gpu-programming-for-mlsys/code/roofline_capstone.py
教材正文 Parts I-IV 收束，appendix 转为按需查阅资料
appendix/benchmarking_gpu_kernels 第 1 个知识点：定义计时边界
完整边界对比脚本：modern-gpu-programming-for-mlsys/code/benchmark_timing_boundary.py
CPU 算子分发、host launch、GPU dispatch 与 kernel execution 的边界
PDL 的依赖启动、早启动与 programmatic completion 等待契约
Dynamic Parallelism 的 device-side child launch 与同步边界
PDL 不消除 CPU launch；Dynamic Parallelism 不等同于 PDL
```

完整文档索引、当前进度和硬件环境说明见
[modern-gpu-programming-for-mlsys/README.md](modern-gpu-programming-for-mlsys/README.md)。

---

## Quantization

围绕 LLM 低比特推理量化与系统协同设计展开：

| 文档 | 内容 |
|---|---|
| [01-qoq-w4a8kv4.md](quantization/01-qoq-w4a8kv4.md) | QServe 的 QoQ：W4A8KV4、渐进式分组量化、计算感知权重重排、KV4 Attention 与 SmoothAttention |

---

## Communication

| 文档 | 内容 |
|---|---|
| [01-proxy-gdaki-gpi.md](communication/01-proxy-gdaki-gpi.md) | 传统 CPU Proxy、QP 爆炸、GDAKI 提交模式；BlueFlame 与 GPI 的队列所有权差异 |
| [02-mok-scheduling-and-buffers.md](communication/02-mok-scheduling-and-buffers.md) | MoK 的设备端 schedule、dispatch pull / combine push、minibatch overlap、macrobatch ring buffer，以及与 DeepEP Buffer 的对照 |
| [03-low-latency-collectives-and-synchronization.md](communication/03-low-latency-collectives-and-synchronization.md) | 小消息 collective 的 memory ordering、Sentinel、双缓冲 credit、fabric / SHARP、LL128 atomic，以及 `multimem.ld_reduce` 与 AllReduce 的关系 |
| [04-deepep-v1-normal-dataflow.md](communication/04-deepep-v1-normal-dataflow.md) | DeepEP V1 normal：layout、rank/channel dispatch、local expert 路由元数据、handle、combine 与 gate 权重边界 |
| [05-deepep-v1-low-latency-dataflow.md](communication/05-deepep-v1-low-latency-dataflow.md) | DeepEP V1 low-latency：expert-major 固定容量接收区、`recv_count`、handle 回程元数据、weighted combine、RDMA/NVLink 路径与 receive hook |
| [06-deepep-v1-normal-and-low-latency-dataflow.md](communication/06-deepep-v1-normal-and-low-latency-dataflow.md) | Normal 与 low-latency 端到端数据流统一对照：请求内容、rank/expert 布局、计数/handle、gate、同步与数值示例 |
| [07-deepep-v1-get-dispatch-layout-kernel.md](communication/07-deepep-v1-get-dispatch-layout-kernel.md) | 机内 `get_dispatch_layout` kernel：expert/rank 两类 block 分工、shared memory 私有计数 + 按列归约、token-rank 去重、单机 RDMA 分支、CPU 重放验证脚本 |
| [08-deepep-v1-barrier-block.md](communication/08-deepep-v1-barrier-block.md) | 机内 `barrier_block`：信号区分配与 8×8 分布式布局、`+T/−T` 成对 system 原子操作、`__all_sync` 投票、`kSyncOnly`、`<= 0` 防死锁、多线程模拟验证 |
| [09-deepep-v1-notify-dispatch.md](communication/09-deepep-v1-notify-dispatch.md) | 机内 `notify_dispatch`：两次 barrier 交换计数、`rank_prefix_matrix`（只有本列有效）、expert 对齐、`warp_reduce_sum` 算 `channel_prefix_matrix`、pinned mapped 计数器与 −1 哨兵轮询、`num_worst_tokens`、CPU 重放验证 |
| [10-deepep-v1-intranode-dispatch-kernel.md](communication/10-deepep-v1-intranode-dispatch-kernel.md) | 机内 `dispatch` kernel：发收 block 与 3-warp 分工、`Buffer<T>` 布局、环形队列 head/tail 流控与分批、`send_head`、topk 本地化、TMA 两半搬运、release/acquire、named barrier、`__launch_bounds__`/SM 资源/HBM vs L1、多线程模拟验证 |
| [11-deepep-v1-intranode-combine-and-warp-roles.md](communication/11-deepep-v1-intranode-combine-and-warp-roles.md) | 机内 `combine`：dispatch/combine warp 对照、handle 与 `cached_notify_*`、`__any_sync` / `tma_store_wait`、`send_head` 空洞编码、rank-major 与 `recv_topk_idx`、Python 验证 |
| [12-deepep-v1-low-latency-dispatch-kernel.md](communication/12-deepep-v1-low-latency-dispatch-kernel.md) | Low-latency `dispatch` kernel：SEND/RECV phase、原子抢槽、finish=`2×TAG`、count `−n−1`、staging→expert-major 打包、与 normal 对照、Python 验证 |
| [13-deepep-v1-low-latency-dispatch-qa.md](communication/13-deepep-v1-low-latency-dispatch-qa.md) | LL dispatch 精读问答：条带与 warp 角色、staging/slot、finish 三笔账与发 count、`responsible_expert_idx` 双重语义、与 normal channel 类比 |
| [14-deepep-v1-low-latency-combine-and-pack.md](communication/14-deepep-v1-low-latency-combine-and-pack.md) | LL expert-major 先来后到打包、`row`/`slot`/`src_idx` 名词表、`layout_range`+`src_info` 回程、combine SEND/RECV 与加权 reduce |
| [15-deepep-v1-warp-block-queue-matrix.md](communication/15-deepep-v1-warp-block-queue-matrix.md) | Normal/LL × dispatch/combine × intra/inter：warp/block 分工、环形 vs staging、中转数据模型（head/tail 所有权、双环、meta、门铃） |
| [16-deepep-v1-internode-dispatch-combine.md](communication/16-deepep-v1-internode-dispatch-combine.md) | Normal 跨机：RDMA+NVL 双环、dispatch/combine WarpRole 走读、Sender 装箱 vs Coordinator put、极性对调 |
| [17-deepep-v1-internode-deep-dive-qa.md](communication/17-deepep-v1-internode-deep-dive-qa.md) | 跨机深挖问答：layout+notify、18 个 meta、`kRDMASender`、shfl vs syncwarp、combine 两级 reduce、LL combine、tail 只读 / head 取 min |
| [18-deepep-v1-ll-recv-hook-zero-sm.md](communication/18-deepep-v1-ll-recv-hook-zero-sm.md) | LL `return_recv_hook`：phases 拆 SEND/RECV、IBGDA `put_nbi` 后台 DMA、「0 SM」= 等网窗口、与 `async_finish` 互斥 |
| [19-deepep-elect-one-shfl-lane0-hazard.md](communication/19-deepep-elect-one-shfl-lane0-hazard.md) | `elect_one_sync` + `__shfl_sync(..., 0)`：elect 不保证 lane 0、危险/合法对照、CPU 模拟验证 |
| [20-deepep-v2-buffer-coordinates-and-handle-arrays.md](communication/20-deepep-v2-buffer-coordinates-and-handle-arrays.md) | V2 直连：一块 buffer 两套视图、去程 `[src][slot]` vs 回程 `[贡献者][原 token_idx]`；rank-major / expert-major 寄信模型（Route/Layout/ForwardLoc/ReturnInfo/LocalMap）+ 装箱单 + Python 模拟 |
| [21-gpu-initiated-rdma-submission-dc-qp-sharing.md](communication/21-gpu-initiated-rdma-submission-dc-qp-sharing.md) | GPU-initiated RDMA 完整提交链：SM source payload、GPU/proxy-submitted、dbrec/UAR doorbell、WQE fetch、CQE、GPU/NIC DMA、DC/DCI/DCT/AV、QP sharing 与 fence scope |
| [22-gpu-initiated-communication-performance-cost-model.md](communication/22-gpu-initiated-communication-performance-cost-model.md) | 论文第 4 章性能成本解剖：issue/put+completion/RTT、DBR/ordering、QP lookup/queue management/completion scope、CPU proxy R/T/B/handoff、共享 QP、kernel occupancy 与 NIC active connection 代价 |
| [23-deepep-rank-major-vs-expert-major-dataflow.md](communication/23-deepep-rank-major-vs-expert-major-dataflow.md) | DeepEP 两条主干数据流对照卡：V1 机内 rank-major（channel / prefix / send_head）vs V1 LL expert-major（layout_range / src_info / `[expert][t]`） |
| [24-deepep-v2-hybrid-scaleout-scaleup-dataflow.md](communication/24-deepep-v2-hybrid-scaleout-scaleup-dataflow.md) | V2 Hybrid：Notify→Scaleout→Forward→Epilogue→Combine Scaleup/Forward→reduce；三张钥匙表与极性对偶 |
| [25-deepep-v2-engram-fetch-rdma-get.md](communication/25-deepep-v2-engram-fetch-rdma-get.md) | V2 Engram：按 entry index 的 RDMA GET；defer 首包 + Aggregate + flush_async；doorbell=本卡 GPU→本机 NIC；fetch/wait 拆核 |
| [26-deepep-v2-pp-send-recv-ring.md](communication/26-deepep-v2-pp-send-recv-ring.md) | V2 PP：环上 prev/next；四区×inflight 槽；TMA staging→put+到达 signal；recv 拷出→释放 signal |
| [27-deepep-ep-train-infer-and-backward-dual.md](communication/27-deepep-ep-train-infer-and-backward-dual.md) | 主路径=EP（推理/训练）；PP/Engram/CP=实验旁路；反传=dispatch↔combine 对偶，复用 handle，无内置 autograd |
| [28-deepep-eplb-logical-physical-expert-map.md](communication/28-deepep-eplb-logical-physical-expert-map.md) | EPLB：DeepEP 只认物理槽整除；框架 logical→physical + 冗余副本 + 搬权重；DeepSeek/SGLang/vLLM |
| [29-mok-moe-task-graph-and-grouped-gemm.md](communication/29-mok-moe-task-graph-and-grouped-gemm.md) | MoK 计算编排：任务表公式与数值、grid 上界 vs 真实 cluster、CLC `try_cancel` 抢活与 drain、`compute_cluster_idx`→(expert,row block,col block) 走查、五个计数器的 `required_count`、bwd replay；附 CPU 复算脚本 |
| [48-fused-comm-producer-nvshmem-quiet-signal.md](communication/48-fused-comm-producer-nvshmem-quiet-signal.md) | 通算融合里 Producer 承担通信、NVSHMEM 本地与远端寻址，以及 quiet 与 signal 的完成语义 |
| [50-nvshmem-put-get-quiet-signal-example.md](communication/50-nvshmem-put-get-quiet-signal-example.md) | 2 个 PE 上的 put、quiet、signal、wait 与 get：完整程序、逐步数值、本地复算和预期输出 |
| [51-rail-optimized-topology-rails.md](communication/51-rail-optimized-topology-rails.md) | rail 是按 GPU 编号对齐的通路；同 rail 只走对应 leaf，跨 rail 经过 spine |
| [49-green-context-cooperative-cluster-residency.md](communication/49-green-context-cooperative-cluster-residency.md) | Green Context 的 SM 划分与对齐、Cooperative Launch、单次通信窗口内的 persistent，以及 `clusterDim=2` 与同一 GPC |
| [52-comm-compute-overlap-zhihu-ch1-interview.md](communication/52-comm-compute-overlap-zhihu-ch1-interview.md) | 知乎通算 overlap 第一章精读：SM/Warp Specialization、同 kernel、NVSHMEM Device API、SM 配额与 Green Context；16 题接到 PD-KV / MoE |
| [53-nvidia-senior-operator-interview-themes.md](communication/53-nvidia-senior-operator-interview-themes.md) | NVIDIA 高级算子面试主题卡：3DGS、bev_pool_v2/Orin TRT、FlashAttention/EAGLE、MoE/vLLM、寒武纪→NVIDIA |
| [54-deepep-ar-flag-ordering.md](communication/54-deepep-ar-flag-ordering.md) | DeepEP 序关系：AR 在 packet/path 层拆分、同 QP 可乱序、flag-before-data、atomic fence 约多 1 RTT |

## DeepSeek-V4

基于 [SGLang](https://github.com/sgl-project/sglang) 源码梳理。

| 文档 | 内容 |
|---|---|
| [architecture.md](models/deepseek_v4/architecture.md) | 模块树、MQA / CSA / HCA、MoE、KV 与压缩状态 |
| [mhc.md](models/deepseek_v4/mhc.md) | mHC 动机、公式、Sinkhorn、层内数据流与伪代码 |
| [mqa.md](models/deepseek_v4/mqa.md) | MQA 投影形状、单 KV head、RoPE/nope、CSA/HCA 与 Attention 数据流 |

## DeepSeek-V4.1-Flash

对照 Tech Report（CED + CSA2）的教学玩具，以及与 HF `config.json` 同拓扑的随机初始化参考实现。

| 文档 | 内容 |
|---|---|
| [architecture.md](models/deepseek-v4.1-flash/architecture.md) | CED 分界、CSA2 Full/Reindex/Reuse、SWA+稀疏双分支 |
| [structure-walkthrough.md](models/deepseek-v4.1-flash/structure-walkthrough.md) | 40 层会话总图：mHC mixes / Engram gate / reuse·reindex / SWA replay |
| [extensions.md](models/deepseek-v4.1-flash/extensions.md) | 视觉 / Engram / DSpark / FP4 / 层级 Indexer |
| [swa-bounded-replay.md](models/deepseek-v4.1-flash/swa-bounded-replay.md) | \(J_{exact}/J_{bounded}\)、\(L\cdot W\) vs \(W\) 代价 |
| [mega-mhc.md](models/deepseek-v4.1-flash/mega-mhc.md) | Single-Pass 错位与 Mega-mHC \((n+1)d\) 读写 |
| [engram-prefetch.md](models/deepseek-v4.1-flash/engram-prefetch.md) | hash 可提前、RDMA 与 block0 重叠 |
| [hierarchical-indexer-topk.md](models/deepseek-v4.1-flash/hierarchical-indexer-topk.md) | `select_candidate_blocks` 五步（块 max、钉最新块、top-2048）、Top-512 各层搜索域、两个 16,384 巧合 |
| [reference/reference.md](models/deepseek-v4.1-flash/reference/reference.md) | 40 层官方拓扑、`meta` 建图 + CPU smoke；不加载权重 |
| 玩具脚本 | `toy_v41_flash.py` / `toy_extensions.py` / `toy_swa_bounded_replay.py` / `toy_mega_mhc.py` / `toy_engram_prefetch.py` |

## DeepInfer

基于 [DeepInfer 源码](https://github.com/deepseek-ai/DeepInfer)，记录离线推理执行链、YOCO/SWA cache 行为与异步调度。

| 文档 | 内容 |
|---|---|
| [architecture.md](models/deepinfer/architecture.md) | `LLM.generate()` 到 model forward 的执行骨架；YOCO 的 KV source/consumer、`shared_hidden` 与 cache alias |
| [swa-bounded-replay.md](models/deepinfer/swa-bounded-replay.md) | 主/block KV 与 SWA KV 的存储边界；精确/有界窗口公式；encoder/decoder replay；开源 mask/compact 开关与生产策略边界 |
| [zero-overhead-scheduling.md](models/deepinfer/zero-overhead-scheduling.md) | ZOS 的 forward/post-process/sample 流水；`DEEPINFER_ZERO_OVERHEAD_SCHEDULING` 默认值；zero-overhead 与 CUDA Graph/device launch 的区别 |
| [speculative-decoding.md](models/deepinfer/speculative-decoding.md) | DFlash draft 与 target 验证；Engine/Scheduler/Worker 实际执行回路；MTPVarlen 动态预算；ZOS 跨轮 CPU/GPU overlap 与同步边界 |

## GLM-5.3

Text-only 主干（`GlmMoeDsaForCausalLM` 一脉）。**不要**和 `glm-5.3-flash/` 混读。

| 文档 | 内容 |
|---|---|
| [architecture.md](models/glm-5.3/architecture.md) | MLA / DSA / MoE 主干结构 |
| [mla.md](models/glm-5.3/mla.md) | MLA 投影、latent KV cache、RoPE/nope |
| [dsa.md](models/glm-5.3/dsa.md) | DSA indexer、top-k、skip 复用、KPool 与 MLA 关系 |

## GLM-5.3-Flash

`Glm5Next*`：hybrid **KDA + MLA**，可选 mHC / 多模态。

| 文档 | 内容 |
|---|---|
| [architecture.md](models/glm-5.3-flash/architecture.md) | KDA、MLA、DSA、mHC、多模态入口与 DFlash capture |
| [radix_linear_attention.md](models/glm-5.3-flash/radix_linear_attention.md) | `RadixLinearAttention` 层壳、KDA gated delta 递推、prefill chunk / decode、conv/SSM cache |

## Kimi-K3

| 文档 | 内容 |
|---|---|
| [architecture.md](models/kimi-k3/architecture.md) | 配置一览、MLA/KDA 混排、MoE、AttnRes（bank + prefix）、forward / logits |

## Qwen3.8

**Qwen3.8-2.4T-A95B**（`qwen3_5_moe_text`）。Hybrid = GDN + **Gated GQA**，**没有** QSA / PLE。

| 文档 | 内容 |
|---|---|
| [architecture.md](models/qwen-3.8/architecture.md) | 配置、GDN/Gated GQA 混排、Sparse MoE |

## Qwen3.8-Flash-Next

Qwen4 架构预览（`qwen4_exp`）：GDN + **QSA**，**Gated Residual（HC×4）**，**N-gram / PLE ~51B**。

| 文档 | 内容 |
|---|---|
| [architecture.md](models/qwen3.8-flash-next/architecture.md) | 配置总览、GDN/QSA 混排、HC Mix/Combine、PLE 入口 |
| [qsa.md](models/qwen3.8-flash-next/qsa.md) | c4 压缩 indexer、`update_compressed_index_cache`、expand_blocks / unfinished 尾巴、稀疏 GQA、MTP IndexShare |
| [ple.md](models/qwen3.8-flash-next/ple.md) | PLE 动机、可学习 N-gram 表、int64 hash、`gate(norm(Q),norm(K))`、注入 HC、host offload |

## MiMo-V2.6-Flash

| 文档 | 内容 |
|---|---|
| [architecture.md](models/mimo-v2.6-flash/architecture.md) | 多模态编码器、SWA/GA + GQA 公式、稀疏 MoE 与 MTP |
| [block-sparse-attention.md](models/mimo-hysparse/block-sparse-attention.md) | HySparse 的 `Q'`、Top-K K/V block gather、候选内 dense attention、SWA 双分支与 causal mask |

要点备忘：

- **QSA**：先 top-k **block** → `expand_blocks` 成 token index → 读**原始** K/V；未满 4-token 尾巴强制并入。
- **PLE**：预训练学好的查表（非 token emb 拷贝）；推理冻结，可放 host；hash = 乘数 + XOR + 素数模。

## MiMiMo（HySparse2 expert-tied loop）

研究披露（arXiv:2612.13385），不是可下载的 MiMo 卡。~700B HySparse2 上对 self-decoder L2–23 再跑一遍；两遍只共享 experts（+0.74% 参数），对照 depth upcycling（+38%）。

| 文档 | 内容 |
|---|---|
| [architecture.md](models/mimo-mimimo/architecture.md) | 与 MiMo 产品边界、三种 loop、伪代码、SFT 数字、和 Inkling 对照 |

---

## Inkling 2 Mini（26.4B，looped 主干）

**24 份权重、48 次层应用**：prelude 1–6 + core 7–18（跑 3 遍）+ coda 19–24。中间 12 层的参数只存一份，靠跨 pass 门控 + 深度残差把它「循环」起来。

| 文档 | 内容 |
|---|---|
| [architecture.md](models/inkling-2-mini/architecture.md) | 分段预算（24 vs 48）、尺寸常量、前向骨架、core 一层拆解（门控消息 / AttnRes / GQA / MoE）、参数账反推、推理侧后果 |
| [looped-transformer.md](models/inkling-2-mini/looped-transformer.md) | looped 机制本体：族谱对照、设计四问（循环哪段 / 共享什么 / 轮间耦合 / 怎么不发散）、稳定器清单、**AttnRes 三种打分 + bank 记账**、成本模型、七句检查清单 |
| [code/mini_looped.py](models/inkling-2-mini/code/mini_looped.py) | 可运行 numpy 骨架（无第三方依赖）：打印 distinct / applications / active / weight touches 四本账，并复算 26.4B–3.4B 的参数分解 |
| [code/attn_res_demo.py](models/inkling-2-mini/code/attn_res_demo.py) | 可运行（numpy）：无 query / 带 query / per-stream 三种打分、Kimi-K3 bank+prefix 记账、凸组合不放大范数与 softmax 饱和的量化对比 |

要点备忘：

- **三个 pass 同一起点**：prelude 输出同时喂三个 pass，不是串联的深网络；第 2、3 个 pass 靠 `gate(h, prev[i])` 注入上一轮的块输出。
- **门控回注是 looped 的灵魂**：去掉它，12 层套 3 遍就等于一个 12 层网络前向三次，深度没有真正变深。
- **MoE 大概率铺满 24 层（推断）**：单专家 \(3\times2304\times1152\approx7.96\text{M}\)，24 层 × 128 专家 ≈ 24.5B（93%）；反解稠密 ≈ 1.9B，活跃 = 1.9 + 1.53 ≈ 3.47B ≈ 图上 3.4B。图上把 MoE 只画在 core 只是放大展示。
- **省参数、费算力、不省 KV**：prefill 按 48 层付，KV cache 按 24 层存但中间 12 层每轮重算；1M 上下文的 KV 显存几乎全在 4 层 global 上（≈12GB fp16）。
- **那一堆 clip / softcap 不是表达力来源，是可收敛性来源**：QK L2 clip、V norm、RMSNorm、logit softcap 30、门控残差、SwiGLU gate softcap，作用是给每一轮的增益加上界。
- **AttnRes 买的是梯度通路，不是表达力**：\(\partial\,\mathrm{out}/\partial s_j=\alpha_j>0\)，梯度直达任意历史源、不必穿过中间层；代价是 `srcs` 存储 \(O(LTH)\)，Kimi-K3/Inkling 用 bank（每 block 写一行）压到 1/6～1/12。

---

## License

[MIT](LICENSE)
