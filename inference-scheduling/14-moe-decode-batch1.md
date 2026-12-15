# B=1 的 MoE decode：字节、kernel 与公开测量

```text
本次讲解位置
章节：inference-scheduling
小节：B=1 MoE 模型 decode 的优化
知识点：单 token decode 的专家权重读取、GEMV 路径、CUDA Graph 与小并发并行方式
上次：13 · attention backend 的 KV 布局与 kernel 分派
下次：按层时间线区分权重读取、launch 空隙和通信等待
```

## 为什么现在讲这个

B=1 的 MoE decode 每步只处理 1 个 token。一层里参与计算的是 top-k 个专家，外加共享专家。每个被选中的专家权重只服务这一个 token，计算形状接近 GEMV。耗时由权重读取、KV 读取、kernel 启动和层间同步共同决定。

一层 decode 的字节量按这个口径估：

```text
bytes ≈ k × |expert| × b_w
      + |shared expert| × b_w
      + |KV 读取| × b_kv
      + 激活与路由的小流量
```

`b_w` 是权重每个参数的字节数。上下文变长后，KV 读取会和专家权重处于同一量级。

## 减少每步读取的字节

- 专家权重量化：FP8、FP4/NVFP4、INT8/INT4 按字节比例缩短权重读取。B=1 时专家计算处于带宽受限区，延迟接近按字节下降。路由 logits 保持 FP32，专家计算使用低精度。
- KV 压缩：GQA/MQA、MLA、KV 的 FP8/INT8，以及滑动窗口或稀疏注意力，减少每步读取的历史。
- 只读被路由到的专家。kernel 按 top-k 下标取权重。
- 权重按专家连续存放，并对齐到向量加载宽度。

专家卸载到 CPU 时，B=1 的搬运由单个 token 承担。Mixtral-8×7B 的单专家约 336 MB、top-2。两个专家都不在 GPU 时，一层最多搬运约 `2 × 336 = 672` MB。这种部署里，热专家常驻、下一层专家预取、冷专家留在 CPU 计算，决定 PCIe 流量。见 [08 · PDScope](./08-pdscope-prefill-decode-moe-offload.md)。

## 小 batch 使用 GEMV

公开实现把 token 数很少的 decode 从 grouped GEMM 分到 GEMV。

| 来源 | 条件 | 测量 |
|---|---|---|
| [vLLM #41379](https://github.com/vllm-project/vllm/pull/41379) | Gemma4 MoE，`T≤8` 走 CUDA GEMV，`T>8` 回到 Triton `fused_experts` | H200、CUDA Graph 打开。TP=2、BS=1 的 TPOT 从 3.93 ms 到 2.82 ms；TP=1、BS=1 从 4.37 ms 到 3.22 ms。BS=3 到 8 的改善约 34%–46% |
| [ONNX Runtime #29038](https://github.com/microsoft/onnxruntime/pull/29038) | GPT-OSS-20B batch-1，INT4/INT8 MoE GEMV | H200 端到端生成吞吐相对 CUTLASS grouped GEMM 约高 15%。INT8 微基准相对 grouped GEMM 为 1.21×–1.49× |
| [SGLang #31836](https://github.com/sgl-project/sglang/pull/31836) | 仅 `M==1`，跳过按专家排序，gate+up、SiLU、down 与加权归约收成两个 Triton kernel | H200、Qwen3-30B-A3B、bf16、CUDA Graph 打开时，端到端 decode 延迟约改善 1.2%。`M≥2` 继续走 grouped GEMM |

vLLM 这条路径在 `T=1, K=8, N=352` 时启动 1408 个 block，铺到 132 个 SM。`T≈16` 之后，同专家 token 之间可以复用权重，grouped GEMM 更合适。

小 M 的矩阵乘需要单独选型。把 M=1 pad 到 Tensor Core 的 tile 后，访存流水更好，同时多算了空行。以专家权重带宽和整层时间为准。

## 收掉小专家 GEMM 周围的固定开销

decode 时每个专家只有少量 token。路由、gather、Gate-Up、激活、Down、top-k 加权还原如果分成多个 kernel，launch 和中间结果的 HBM 往返会占到和 GEMM 相近的时间。

[HPC-Ops 与 SGLang 的说明](https://www.lmsys.org/blog/2026-08-07-hpc-ops-sglang/) 采用这些做法：

- Gate-Up 按路由下标直接读原 token。
- SiLU-and-mul 和 FP8 再量化合成一个 kernel，结果直接给 Down。
- 用 task map 驱动 persistent expert GEMM。
- Programmatic Dependent Launch 让后一个 kernel 的启动叠在前一阶段尾部。

H20 上相对 SGLang/vLLM 的较优基线，Hy3 的 MoE 平均加速为 TP8/EP1 的 1.08×、TP1/EP8 的 1.21×。H200 上 Qwen3 在 8 个 token 时相对 Triton 最高 4.21×。

[FlashInfer #1734](https://github.com/flashinfer-ai/flashinfer/issues/1734) 在 B200、Llama 4 Scout、TP=1、BS=1 上测到：latency 后端 TPOT 7.60 ms，CUTLASS 后端 12.84 ms。对应开关是 `VLLM_FLASHINFER_MOE_BACKEND=latency`。

[FlashInfer #3014](https://github.com/flashinfer-ai/flashinfer/pull/3014) 处理 CUTLASS MoE 的辅助 kernel。128 专家、top-8 时约 120 个专家为空。改动包括去掉 CUTLASS 不会读取的 N 维 scale padding、空专家提前返回，以及把 stride 计算摊到多个 SM。

[PyTorch 的 locality-aware 说明](https://pytorch.org/blog/accelerating-moe-model/) 针对 decode 里的瘦矩阵。Split-K 约再快 18%–20%。column-major 调度提高权重列复用。H100、M=2 时 L2 命中率约 2.54 倍，全局 load 约少 49%，kernel 在 bs=2 快 2.7×。

路由、softmax、top-k 可以合成一个 kernel，下标留在 GPU 上。CUDA Graph 捕获整步 decode 时，batch、top-k 和 padding 后的元数据形状保持固定。

## CUDA Graph 与固定形状

[One launch per token](https://hgali.sh/one-launch-per-token) 以 OLMoE-1B-7B 为例：64 个专家里每个 token 走 8 个，实际读取约 1.3B 参数、2.36 GB，按带宽计算的下限约 2.34 ms。路由每步变化，每步仍是 8 个专家，形状固定。选中的专家 ID 写入静态 GPU tensor，专家 kernel 按下标取权重。测量结果是 eager PyTorch 19.53 ms/token，vLLM 0.11 为 3.70 ms，融合 MoE megakernel 为 3.28 ms。

DeepGEMM 的 masked grouped GEMM 为 CUDA Graph 下的 decode 准备：每个专家保留固定容量，device 上的 `masked_m` 标出有效行。它和 DeepEP 低延迟 dispatch 的输出布局配套。

DeepEP 的 normal 模式面向 prefill 吞吐。low-latency 模式面向 decode，支持 CUDA Graph，并预先分配固定内存。SGLang 的 `--deepep-mode auto` 在 decode 使用 low-latency。vLLM 对应 `--all2all-backend deepep_low_latency`。

TensorRT-LLM 的低延迟配置使用 attention TP、MoE EP，并打开 CUDA Graph。每个 rank 激活的 token 很少时，MoE forward 的时间由 launch 和固定成本决定。attention 已经是 TP 时，小 token 数下 hybrid TP×EP 需要和纯 EP 一起测量。

## 小并发时的并行方式

[DeepInfer discussion #224](https://github.com/deepseek-ai/DeepInfer/discussions/224) 记录了 8×B200、DeepSeek-V4.1-Flash、EP4 的低并发 decode。EP 路径上，mega MoE 每步约有 7 ms 固定成本，约合每层 175 µs，来自 kernel 内的 dispatch/combine 和 barrier。per-rank batch 为 1 时，MLP 约 11.3 ms，attention 约 5.1 ms，整步约 15.6 ms。同样的低并发点，vLLM/SGLang 使用 TP4，整步约 5.6 ms。

Ant Group 在 H20 上测量 DeepSeek-R1 decode：batch 8 时 EP32 为 293 token/s，EP16 为 278；batch 32 时 EP16 为 675，EP32 为 585。差异与 NVLink 上留下的流量比例有关，EP16 约一半，EP32 约四分之一。

Tensor Parallel 把每个专家的计算拆到多卡，每层增加 all-reduce。B=1 的消息很小，通信时间由延迟决定。Expert Parallel 把 token 送到持有该专家的 rank，dispatch 和 combine 是小消息。热专家复制可以让本卡直接计算高频专家。

## 专家不在显存里

[FreeToken 的 decode 说明](https://github.com/FlashML-org/FreeToken/blob/main/docs/performance/decode.md) 在 RTX PRO 6000、Qwen3.6-35B-A3B NVFP4、bs=1 上给出：

```text
step time ≈ t_hit + misses per step × bytes per expert / PCIe bandwidth
misses per step = miss rate × MoE layers × top_k
```

该机器上 PCIe 约 50 GB/s，单专家约 1.77 MB。缓存覆盖 20% 专家时，估算 7.5 ms/step。`hybrid` 把一部分 miss 经 PCIe 送到 GPU，其余在 CPU 上计算。缓存比例低于大约 40%–50% 时 hybrid 更快；接近全部常驻时，offload 更快。

权重从本地盘按 token 读取时，跨序列的专家重叠可以接近 0。此时增大 batch 摊薄不了专家读取。

昇腾 910C 的调优记录里，上游 `MOE_PREFETCH_TOKEN_THRESHOLD` 为 96。改成 1 后，c=1 也会在当前层计算时把下一层权重预取进 L2。报告的收益是 c=1 改善 0.1 ms，c=4 的 TPOT 改善 0.2 ms。

## 投机解码

投机解码和 MTP 让主模型一次验证 `γ+1` 个 token，串行 decode 步数下降。验证阶段读取的专家权重，是这 `γ+1` 个 token 路由结果的并集。草稿 token 落到不同专家时，这一步的权重字节大于单 token 的 k 个专家。

一篇公开笔记给出 Qwen3-30B-A3B、H100 的数字：标准 decode 45 tok/s，投机解码 k=5 为 78 tok/s，再加上 EP 优化为 92 tok/s。同一篇给出的 Mixtral 8x7B、H100 数字是：逐专家循环约 1.8 ms/token，grouped GEMM 约 1.1 ms，gate+up 融合约 0.9 ms，再加 CUDA Graph 约 0.7 ms。

## 按层判断下一步

| 观察 | 对应做法 |
|---|---|
| 专家 GEMV 时间长，带宽未到峰值 | 权重布局、向量化加载、低精度权重 |
| 专家 GEMV 已接近带宽上限 | 继续减少字节：更低精度、只读被选中的专家 |
| 上下文很长，attention 占比高 | KV 量化、MLA/GQA、split-KV、稀疏或窗口注意力 |
| kernel 之间有空隙 | 融合、CUDA Graph、persistent kernel |
| 多卡时通信等待长 | 比较 TP、hybrid TP×EP、热专家复制和低延迟 EP |
| 单请求延迟由串行步数决定 | 投机解码或 MTP，并核对专家并集带来的额外权重读取 |

## 字节估算脚本

[`examples/moe_decode_batch1_bytes.py`](./examples/moe_decode_batch1_bytes.py) 按上面的口径计算一层的专家权重字节，以及两个专家都不在 GPU 时的搬运量。

```bash
cd ~/Downloads/learning_notes
python3 inference-scheduling/examples/moe_decode_batch1_bytes.py
```

预期输出：

```text
Mixtral cold experts: 2 * 336 MB = 672 MB
active expert bytes: k=8, params_per_expert=1000000, bytes_per_param=1 -> 8000000
```

## 自测

1. B=1、top-k 为 8 时，一层路由专家权重要按几个专家计算读取量？
2. Gemma4 的 GEMV 路径在 token 数超过多少后回到 grouped GEMM？
3. CUDA Graph 下，路由结果变化时，形状为什么仍能保持固定？
4. DeepEP 的 decode 路径使用哪一种 dispatch？
5. Mixtral 两个专家都不在 GPU 时，一层最多搬运多少专家权重？

<details>
<summary>答案</summary>

1. 按 8 个被选中的专家计算。
2. `T>8` 回到默认 `fused_experts`；文中给出的交叉点约为 `T≈16`。
3. 每步选中的专家个数固定。专家 ID 写入静态缓冲，kernel 按下标取权重，图记录的形状不变。
4. low-latency dispatch，并配合 masked grouped GEMM。
5. `2 × 336 = 672` MB。

</details>
