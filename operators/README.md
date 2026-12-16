# 算子开发

集中记录高性能算子（CUDA / Triton / TileLang 等）从问题建模到上板验证的知识点。
与 [`ascendc/`](../ascendc/)（AscendC CPU 孪生工程环境）、[`modern-gpu-programming-for-mlsys/`](../modern-gpu-programming-for-mlsys/)（GPU layout / Tensor Core / GEMM）互补：那边偏硬件与编程模型，这边偏**算子工程闭环**。

## 目录

```text
operators/
├── README.md
├── 01-triton-for-loops.md  # Triton 分块循环与累加
├── 02-triton-matmul-blocked-kernel.md  # Triton blocked GEMM 与 K-loop
├── 03-triton-low-memory-dropout.md  # Triton seeded low-memory dropout
├── 04-triton-type-promotion.md  # Triton type promotion
├── 05-triton-broadcasting-and-chained-comparisons.md  # Broadcasting 与链式比较
├── 06-triton-differences-from-numpy.md  # 与 NumPy/Python 的语义差异
├── 07-triton-gluon-programming-model-and-layouts.md  # Gluon 编程模型与 layouts
├── 08-triton-gluon-async-tma-and-pipelining.md  # async copy、TMA 与流水线
├── 09-triton-gluon-wgmma-and-tcgen05.md  # WGMMA、TMEM 与 tcgen05
├── 10-triton-gluon-persistent-warp-specialization.md  # persistent 与 warp specialization
├── 11-triton-gluon-blackwell-dataflow-and-convolution.md  # gather/scatter、scaled MMA、CLC、im2col
├── 12-triton-gluon-multicta-and-capstone.md  # CGA、multicast、2CTA 与 capstone GEMM
├── 13-flashmla-sparse-attention-reading-guide.md  # FlashMLA sparse decode：API、paged KV、split-KV 与 softmax merge
├── 14-flashkda-kda-dataflow-reading-guide.md  # FlashKDA KDA：chunkwise delta rule、K1/K2 与 recurrent state
├── 15-deepselect-threshold-topk.md  # DeepSelect：阈值筛选式精确 TopK 与候选重选
├── 16-official-flash-attention-varlen-paged.md  # 官方 FlashAttention：varlen/ragged prefill 与 paged KV decode
├── 17-cuda-operator-analysis-methodology.md  # CUDA 算子分析方法论：分类→roofline→tile 反推（GELU / MoE dW）
├── 18-muon-newton-schulz-update.md  # Muon 单步更新：5 步 Newton–Schulz、奇异值标量映射、对拍分层
├── 19-ols-least-squares.md  # OLS 最小二乘：正规方程、单 kernel GJ 求解、κ² 判据与不开 GPU 的索引仿真
├── 20-text-watermarking.md  # Text watermarking：keyed sampling、哈希契约、Gamma 检测与可运行 CPU trace
├── 21-interview-sm-structure.md  # 算子面试 Q1：SM 四分区、CUDA Core / Tensor Core / Register File，以及 occupancy 容量账
├── 22-interview-h-b-chip-floorplan.md  # 算子面试补充：H100/H200 单 die 与 B200 双 die 的 GPC、L2、HBM 排布
├── 23-interview-gpc-vs-tpc.md  # 算子面试补充：GPC 与 TPC 的包含关系、硬件内容和 cluster 放置范围
└── code/
    ├── cuda/       # 原生 CUDA / WMMA；含 OLS 的单 kernel 求解与「不开 GPU」的索引仿真
    ├── muon/       # Muon 内核（基线已对拍 + SYRK 优化版）与规格参考对拍、两版计时脚本
    ├── triton/     # OpenAI Triton；含固定 revision 的 gluon 教程归档
    ├── tilelang/   # TileLang DSL
    ├── flashmla/   # FlashMLA 数学 trace 示例
    ├── flashkda/   # FlashKDA chunk recurrence 数学 trace 示例
    ├── flash_attention/  # ragged packing 与 paged KV 地址映射 trace
    ├── watermarking/  # text watermarking 哈希、选择器与检测统计的可运行 trace
    └── deepselect_threshold_demo.py  # DeepSelect 阈值 TopK 的 CPU 可运行模型
```

| 后端 | FP16 原地加 `A += B` | BF16 `C = A @ B.T` |
|---|---|---|
| CUDA | [code/cuda/fp16_inplace_add.cu](code/cuda/fp16_inplace_add.cu) | [code/cuda/bf16_gemm_at_bt.cu](code/cuda/bf16_gemm_at_bt.cu) |
| Triton | [code/triton/fp16_inplace_add.py](code/triton/fp16_inplace_add.py) | [code/triton/bf16_gemm_at_bt.py](code/triton/bf16_gemm_at_bt.py) |
| TileLang | [code/tilelang/fp16_inplace_add.py](code/tilelang/fp16_inplace_add.py) | [code/tilelang/bf16_gemm_at_bt.py](code/tilelang/bf16_gemm_at_bt.py) |

> 评测平台通常只收 CUDA 的 `extern "C" run_kernel`；Triton / TileLang 便于本地对照与学习。

## 主题路线

1. **算子是什么**：host / device 边界、dispatch、kernel launch、输入输出约定。
2. **正确性闭环**：参考实现、数值误差、边界 shape、CPU 孪生 / 仿真 vs 真机。
3. **性能模型**：算力 / 带宽 bound、访存合并、占用率、流水与双缓冲。
4. **典型算子族**：Elementwise → Reduce → GEMM → Attention / Softmax → 融合算子。
5. **工程交付**：接口设计、dtype / layout、版本与平台差异、profiling 与回归。

## 阅读提示

- Ascend 工程环境与 `add_custom` 示例见 [`ascendc/`](../ascendc/)。
- GPU layout、Tensor Core、pipeline 细节见 [`modern-gpu-programming-for-mlsys/`](../modern-gpu-programming-for-mlsys/)。
- 量化相关 GEMM / Attention 算子见 [`quantization/`](../quantization/)。
- 笔记以「能复现」为准：完整代码、具体数值轨迹、可执行验证命令；缺硬件时写明静态校验与运行时校验的边界。

## Triton 学习笔记

| 文档 | 内容 |
|---|---|
| [01-triton-for-loops.md](01-triton-for-loops.md) | `for range` 分块遍历、尾块 mask、跨轮累加与 `tl.static_range` |
| [02-triton-matmul-blocked-kernel.md](02-triton-matmul-blocked-kernel.md) | Triton 官方 blocked GEMM：program/tile 映射、二维 pointer grid、`tl.dot` K-loop、L2 分组与 autotune |
| [03-triton-low-memory-dropout.md](03-triton-low-memory-dropout.md) | Triton 官方 low-memory dropout：`(seed, global offset)` 现场生成 mask、Philox PRNG、inverted dropout 与 recompute 状态管理 |
| [04-triton-type-promotion.md](04-triton-type-promotion.md) | Triton type promotion：kind/width/signedness、tensor-scalar 特殊规则、除法取模例外与 broadcasting 的区别 |
| [05-triton-broadcasting-and-chained-comparisons.md](05-triton-broadcasting-and-chained-comparisons.md) | Triton broadcasting：左补一、维度相等或为 1、虚拟扩展成本边界；chained comparisons：逐对比较、elementwise AND、操作数只求值一次与 runtime 不短路 |
| [06-triton-differences-from-numpy.md](06-triton-differences-from-numpy.md) | Triton 与 NumPy/Python 的差异：runtime 整数除法/取模向零截断、`tl.constexpr` 的 Python 取整、越界 float-to-int cast 与变量作用域 |
| [07-triton-gluon-programming-model-and-layouts.md](07-triton-gluon-programming-model-and-layouts.md) | Gluon 编程模型与 layouts：`BlockedLayout`、`SliceLayout`、`NVMMASharedLayout`、distributed layout 与显式 layout 控制 |
| [08-triton-gluon-async-tma-and-pipelining.md](08-triton-gluon-async-tma-and-pipelining.md) | Gluon async copy、TMA 与软件流水：`cp.async`、commit group、`mbarrier`、tensor descriptor、代理 fence、TMA store 两个完成点与三缓冲 elementwise add |
| [09-triton-gluon-wgmma-and-tcgen05.md](09-triton-gluon-wgmma-and-tcgen05.md) | WMMA/WGMMA/tcgen05 操作数驻留对照；Hopper WGMMA 与 Blackwell tcgen05：二维 blocked tile/K-loop、TMA 尾块与 mbarrier parity、A 的 register/SMEM 路径、`DotOperandLayout`、异步等待、双缓冲流水、Tensor Memory 容量、TMEM→register→GMEM epilogue |
| [10-triton-gluon-persistent-warp-specialization.md](10-triton-gluon-persistent-warp-specialization.md) | Persistent kernel 与 `gl.warp_specialize`：grouped scheduler、`@gluon.aggregate`、producer/MMA/epilogue 分工与 barrier phase |
| [11-triton-gluon-blackwell-dataflow-and-convolution.md](11-triton-gluon-blackwell-dataflow-and-convolution.md) | Blackwell 数据流与卷积：TMA gather/scatter、`tcgen05_copy`、block-scaled MMA、CLC、TMA im2col 与 implicit GEMM |
| [12-triton-gluon-multicta-and-capstone.md](12-triton-gluon-multicta-and-capstone.md) | CGA/multi-CTA：`cga_layout` 分片与广播、cluster barrier、TMA multicast、2CTA tcgen05、CLC+四角色 capstone GEMM；kernel 开发流程：correctness baseline、profile、逐层引入硬件数据流 |
| [13-flashmla-sparse-attention-reading-guide.md](13-flashmla-sparse-attention-reading-guide.md) | FlashMLA sparse decode：DSA indices 与 paged quantized KV 的接口契约、Python→C++→kernel dispatch、split-KV 稳定 softmax 合并 |
| [14-flashkda-kda-dataflow-reading-guide.md](14-flashkda-kda-dataflow-reading-guide.md) | FlashKDA：逐 token 公式拆解与 LaTeX 数据流图、gate/前缀和与 chunk 时间索引、四种 Q/K 变换与 workspace、U 的残差修正与三角系统推导、数值轨迹、chunkwise delta rule、三角矩阵求解、K1/K2 与 TMA/warp specialization，以及忘／改／读的记忆顺序、token 与分块的分工、四个衰减张量对应的步骤和一块计算的 6 步公式 |
| [15-deepselect-threshold-topk.md](15-deepselect-threshold-topk.md) | DeepSelect：初始窗口精确 TopK、动态阈值过滤、shared-memory 候选重选、RadixSelect 与最小 TopK 对偶；含 CPU 可运行 trace |
| [16-official-flash-attention-varlen-paged.md](16-official-flash-attention-varlen-paged.md) | 官方 FlashAttention：`cu_seqlens` 无 padding 打包、`cache_seqlens` 变长 decode、`block_table` paged KV，以及与 FlashInfer ragged kernel 的区别 |
| [17-cuda-operator-analysis-methodology.md](17-cuda-operator-analysis-methodology.md) | CUDA 算子分析方法论：算子分类、roofline 与机器平衡点、下标三分法（独立维 / 分组维 / 归约维）、tile 尺寸公式反推、block 内分工与 `__launch_bounds__`、双缓冲与合并访存、填零统一边界、按最长段做负载均衡、ncu 诊断表；附 GELU 与 MoE dW 两个完整案例 |
| [18-muon-newton-schulz-update.md](18-muon-newton-schulz-update.md) | Muon 单步更新：`V` 组合与三处待确认参数、整个迭代等价于「奇异值上的标量映射」（`p(1)=0.701`、`max p = 1.2023`、实测 `σ` 区间与 RMS）、复合算子的 roofline、波量化的正确模型（含一次撤回的更正）、SYRK 的 33%、`M>N` 转置写回与一维 grid、对拍四组测试与行带诊断；优化版（SYRK 只算上三角 + `B=cA²+bA` 融合 epilogue + 独立镜像 kernel，`~5.3 → 3.4 ms`）与镜像不能靠 epilogue 双写的推导 |
| [19-ols-least-squares.md](19-ols-least-squares.md) | OLS 最小二乘：`β=(XᵀX)⁻¹Xᵀy` 的三种解法对比、「这道题其实是两个问题」（`32×32` 是 launch 受限、`1000×1e5` 是访存受限）、单 kernel 时间账（0.44 µs 数学 vs 3–5 µs launch）、一线程一输出的 Gram 访存形态、`float 段内 + double 段间` 的累加分层与 `ε√n` 推导、Cholesky 的 `i≥j` 对角更新陷阱、为什么换成 Gauss-Jordan（判据是串行深度不是 FLOP）、`κ²·ε` 预测判据与 `κ≲400` 安全区、不开 GPU 的逐索引仿真；含 Gauss-Jordan 的完整数学推导（`E_c = I − fe_cᵀ` 的构造与三条性质、不变式归纳、SPD 增长因子恰好为 1 的证明、乘数无界而更新有界的相消分析） |
| [20-text-watermarking.md](20-text-watermarking.md) | Text watermarking：Aaronson-Gumbel keyed selector、MurmurHash3 哈希契约、不同上下文样本数 `n`、Gamma 上尾检测、与 RadixAttention/投机解码的关系；含标准库 CPU 参考实现与分布/误报 trace |
| [21-interview-sm-structure.md](21-interview-sm-structure.md) | 算子面试 Q1：SM 的 4 个分区、CUDA Core / Tensor Core / Register File 分工、A100/H100/B200 容量数字，以及寄存器与 shared memory 的 occupancy 账 |
| [22-interview-h-b-chip-floorplan.md](22-interview-h-b-chip-floorplan.md) | H100/H200 的 GH100 层次与 HBM，B200 双 die、L2 分区和 HGX B200 / GB200 的显存口径；含层次计数脚本 |
| [23-interview-gpc-vs-tpc.md](23-interview-gpc-vs-tpc.md) | GPC 与 TPC：2 颗 SM 的成对单位、cluster 的 GPC 放置范围，以及 H100 SXM 的层次计数 |

示例脚本：[sparse_attention_split_merge.py](code/flashmla/sparse_attention_split_merge.py)、[kda_scalar_trace.py](code/flashkda/kda_scalar_trace.py)、[kda_six_step_trace.py](code/flashkda/kda_six_step_trace.py)、[varlen_paged_layout_demo.py](code/flash_attention/varlen_paged_layout_demo.py)、[text_watermark_demo.py](code/watermarking/text_watermark_demo.py)、[gelu_erf.cu](code/cuda/gelu_erf.cu)、[moe_expert_dw.cu](code/cuda/moe_expert_dw.cu)、[ols.cu](code/cuda/ols.cu)、[ols_emul.py](code/cuda/ols_emul.py)、[ols_check.py](code/cuda/ols_check.py)、[ols_math_check.py](code/cuda/ols_math_check.py)、[sm_occupancy_budget.py](code/cuda/sm_occupancy_budget.py)、[chip_floorplan_counts.py](code/cuda/chip_floorplan_counts.py)、[gpc_tpc_scope.py](code/cuda/gpc_tpc_scope.py)、[muon.cu](code/muon/muon.cu)、[muon_opt.cu](code/muon/muon_opt.cu)、[muon_reference_check.py](code/muon/muon_reference_check.py)、[bench_muon.py](code/muon/bench_muon.py)、[for_loop_row_sum.py](code/triton/for_loop_row_sum.py)、[matmul_tutorial.py](code/triton/matmul_tutorial.py)、[seeded_dropout.py](code/triton/seeded_dropout.py)、[type_promotion.py](code/triton/type_promotion.py)、[broadcasting_and_chained_comparisons.py](code/triton/broadcasting_and_chained_comparisons.py)、[numpy_differences.py](code/triton/numpy_differences.py)。Gluon 官方教程按固定 revision 归档在 [code/triton/gluon](code/triton/gluon/)，provenance 与运行范围见 [PROVENANCE.md](code/triton/gluon/PROVENANCE.md)。
