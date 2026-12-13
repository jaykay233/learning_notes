# 20 · AI Core 内部：AIC、AIV、片上存储与搬运

```text
本次讲解位置
章节：ascend-ai-compiler
小节：AI Core 内部的计算核、片上存储和搬运通路
知识点：AIC / AIV、L1、L0A / L0B / L0C、Scalar、MTE 与 FixPipe
上次：05 昇腾 NPU 硬件架构与存储层次
下次：06 环境与工具链
PTX：不涉及，本讲停留在昇腾 AI Core 的硬件结构
```

## 为什么现在讲这个

第 05 讲给出了芯片上的计算单元和存储层次，足够解释融合、切块和搬运重叠为什么影响速度。要把一次矩阵乘或一次向量计算对到具体位置，还需要知道数据落在哪一块片上存储、由哪个核计算、再由哪个搬运单元送出。

本讲以 NPU 架构版本 2201 为主。Atlas A2 与 Atlas A3 使用这一架构，工作模式是分离模式。容量、对齐和核数随型号变化，具体芯片以对应的架构规格页和 CANN `platform_config` 为准。

## 1. 先建立芯片上的位置

主机 CPU 经 PCIe 或系统总线连接到昇腾设备。设备内有多组 AI Core、负责长尾算子和控制的 AI CPU、位于 AI Core 之外的 L2 Cache，以及片外的 Global Memory。

```text
主机 CPU
   │ PCIe / 系统总线
   ▼
昇腾设备
  ├─ AI Core 阵列
  │    每组：1 个 AIC + 2 个 AIV
  ├─ AI CPU
  ├─ L2 Cache          在 AI Core 之外
  └─ Global Memory     HBM / DDR
```

L2 Cache 缓存搬运单元对 Global Memory 的读写。910B1 的 `platform_config` 中，`l2_size=201326592`，即 192 MiB。910B4 的同一字段是 100663296，即 96 MiB。

## 2. AIC 与 AIV

AIV 是 AI Vector 的缩写，指分离模式下负责向量计算的 Vector Core。AIC 是 AI Cube 的缩写，指分离模式下负责矩阵计算的 Cube Core。

分离模式下，矩阵计算单元和向量计算单元各自有独立的 Scalar，分别部署在 Cube Core 和 Vector Core 上。Cube Core 与 Vector Core 按 1:N 组成一组，这一组计为一个 AI Core。2201 上 N 为 2，AI Core 的数量按 Cube Core 计数。

| 名称 | 所在核 | 负责的计算 | 直接使用的存储 |
|---|---|---|---|
| AIC，AI Cube | Cube Core | 矩阵乘、卷积 | L1、L0A、L0B、L0C |
| AIV，AI Vector | Vector Core | 向量计算 | Unified Buffer |

向量计算包括两个向量逐元素相加或相乘，也包括归约、类型转换、倒数、开方，以及激活、归一化这类按元素处理的计算。

Atlas A2 / A3 上，AIC 与 AIV 各自加载自己的代码，彼此通过 Global Memory 交换数据。

耦合模式用于更早的 Atlas 训练系列和推理系列。Cube 和 Vector 在同一个 AI Core 里，共用这个核里的同一个 Scalar。

## 3. 一颗芯片上有多少组 AI Core

分离模式下，`ai_core_cnt` 与 `cube_core_cnt` 相同，`vector_core_cnt` 是它的 2 倍。

| 型号 | AI Core | AIC | AIV |
|---|---:|---:|---:|
| Ascend910B1、910B2、910B2C | 24 | 24 | 48 |
| Ascend910B3、910B4 | 20 | 20 | 40 |
| Atlas A3 的 Ascend910_9362、910_9372 | 20 | 20 | 40 |
| Atlas A3 的 Ascend910_9381、910_9382、910_9391、910_9392 | 24 | 24 | 48 |

更早的 Ascend 910 使用耦合架构，Cube 和 Vector 在同一个 AI Core 里。Ascend910A 与 Ascend910PremiumA 的 `ai_core_cnt` 为 32。`SoC_version=Ascend910B` 且 `Short_SoC_version=Ascend910` 的那一档属于这一代，`ai_core_cnt` 为 30。推理芯片 Ascend310P3 的 `ai_core_cnt` 为 8，配置里另有 `vector_core_cnt=7`。

核数写在 CANN 安装目录的 `platform_config/<型号>.ini` 中，字段为 `ai_core_cnt`、`cube_core_cnt` 和 `vector_core_cnt`。

## 4. L1 Buffer 与 L2 Cache

L1 Buffer 在每个 AIC 内部，是 Cube 使用的片上中转存储。它暂存 Cube 需要反复使用的矩阵块，减少对总线的读写。2201 上容量为 512KB，按 32 字节对齐，推荐排布为 `FRACTAL_NZ`。

L2 Cache 在 AI Core 之外。搬运单元读写 Global Memory 时，数据默认经过 L2。

从 Global Memory 进入 Cube 的路径先到 L1，再进入 L0A 和 L0B：

```text
GM → L2 → L1 Buffer → L0A / L0B
GM → L2 → Unified Buffer
```

## 5. L0A、L0B、L0C

L0A、L0B、L0C 对应 `C = A × B` 的三块数据，是紧挨着 Cube 的片上缓冲。

| 存储 | 内容 | 2201 容量 | 对齐 | 推荐格式 |
|---|---|---:|---|---|
| L0A Buffer | 左矩阵 A，Cube 的一侧输入 | 64KB | 512 字节 | `FRACTAL_ZZ` |
| L0B Buffer | 右矩阵 B，Cube 的另一侧输入 | 64KB | 512 字节 | `FRACTAL_ZN` |
| L0C Buffer | 乘积 C，以及中间累加值 | 128KB | 64 字节 | `FRACTAL_NZ` |

沿 K 维分块累加时，L0C 里已有的部分和也作为输入，和新的乘积加在一起。这一轮累加完成后，结果由 FixPipe 从 L0C 送出。

一次矩阵块的路径：

```text
GM → L1 → L0A / L0B → Cube → L0C → FixPipe → GM 或 L1
```

MTE1 把 L1 中的数据搬到 L0A 和 L0B。搬到 L0A 时格式转为 `FRACTAL_ZZ`，搬到 L0B 时转为 `FRACTAL_ZN`。L1 到 L0A 的带宽为 256 字节/周期，L1 到 L0B 为 128 字节/周期。

FP16 时，Cube 一次完成两个 16×16 矩阵相乘。一个 16×16 的 FP16 块占 `16 × 16 × 2 = 512` 字节，正好是 L0A 和 L0B 的一个对齐单位。更大的矩阵切成适合 L0 容量的小块，逐块送入 L0A 和 L0B，并在 L0C 中累加。

## 6. Scalar 在每个调度核内

Scalar 是核内的调度单元。它执行标量运算和流程控制，包括循环、分支、地址和参数计算，并通过事件同步控制其他执行单元的流水。标量指令由 Scalar 直接执行。Cube、Vector 和搬运指令由 Scalar 发到对应队列，再由相应单元执行。

Scalar 的代码段和数据段来自 Global Memory。ICache 缓存代码段，DCache 缓存数据段。

分离模式下，每个 AIC 有自己的 Scalar，每个 AIV 也有自己的 Scalar。

```text
一组 AI Core
  AIC
    Scalar     发射 Cube / MTE1 / MTE2 / FixPipe
    Cube、MTE1、MTE2、FixPipe
    L1、L0A、L0B、L0C、BiasTable Buffer、Fixpipe Buffer
  AIV
    Scalar     发射 Vector / MTE2 / MTE3
    Vector、MTE2、MTE3
    Unified Buffer
  AIV
    Scalar     发射 Vector / MTE2 / MTE3
    Vector、MTE2、MTE3
    Unified Buffer
```

按这个位置，910B1 有 24 个 AIC Scalar 和 48 个 AIV Scalar。

耦合模式下，Cube 和 Vector 共用同一个 AI Core 里的一个 Scalar。

## 7. 搬运单元各自走哪一段

| 单元 | 2201 上的主要通路 | 所在位置 |
|---|---|---|
| MTE2 | GM → L1，GM → Unified Buffer；也负责 GM → L0A/L0B | AIC 与 AIV |
| MTE1 | L1 → L0A/L0B，L1 → BiasTable Buffer | AIC |
| MTE3 | Unified Buffer → GM | AIV |
| FixPipe | L0C → GM/L1，L1 → Fixpipe Buffer | AIC |

Vector 的输入和输出都在 Unified Buffer 中，典型路径是：

```text
GM → UB → Vector → UB → GM
```

MTE2 把输入搬进 Unified Buffer。Vector 把结果写回 Unified Buffer。MTE3 再把 Unified Buffer 中的结果送回 Global Memory。

Cube 的结果留在 L0C 中。FixPipe 从 L0C 读出结果，送到 Global Memory 或 L1。

## 8. FixPipe 使用的硬件

FixPipe 是 AIC 内部的硬件加速模块，归入搬运单元，配合 Cube 在结果搬出时做随路计算。它使用独立流水 `PIPE_FIX`。

2201 上，FixPipe 指令队列只在 AIC 中，深度为 32。AIV 上这条队列的深度为 0。

| 指令序列 | AIC 队列深度 | AIV 队列深度 |
|---|---:|---:|
| Vector | 0 | 64 |
| Cube | 16 | 0 |
| MTE1 | 32 | 0 |
| MTE2 | 32 | 16 |
| MTE3 | 32 | 16 |
| FixPipe | 32 | 0 |

配套存储是 Fixpipe Buffer，也称 FP Buffer。2201 上容量为 2KB，按 64 字节对齐，存放随路量化和 ReLU 参数。参数先由 FixPipe 从 L1 搬入 Fixpipe Buffer。逻辑位置 `C2PIPE2GM` 对应这块物理存储。

搬出过程中，这块硬件可以完成：

- 量化与反量化，例如 `S322FP16`、`FP322FP16`、`FP322BF16`、`FP322S8`
- ReLU、PReLU、Leaky ReLU
- 格式转换，包括 NZ 到 ND，以及按目标类型做通道合并或通道拆分

量化参数可以是整块结果共用一个系数，也可以按输出通道各用一个系数。按通道量化时，参数按 `uint64_t` 存放，低 32 位表示量化系数。

同一代的 BiasTable Buffer 容量为 1KB，按 64 字节对齐，存放矩阵计算中的 Bias。MTE1 负责从 L1 搬入 BiasTable Buffer。

## 9. 用 910B1 把数量对一遍

910B1 有 24 组 AI Core，因此有：

- 24 个 AIC，48 个 AIV
- 24 个 AIC Scalar，48 个 AIV Scalar
- 每个 AIC 一份 L1、L0A、L0B、L0C 和 Fixpipe Buffer
- 每个 AIV 一份 Unified Buffer，2201 上为 192KB，按 32 字节对齐

一块 16×16 的 FP16 左矩阵占 512 字节。送入 L0A 时按 512 字节对齐。对应的右矩阵同样占 512 字节，送入 L0B。Cube 完成相乘后，结果进入 L0C。若还要沿 K 维累加下一块，L0C 保留部分和；累加结束后，FixPipe 把结果送到 Global Memory 或 L1。

## 10. 自检

1. AIV 和 AI Vector 是什么关系？做矩阵乘的核叫什么？
2. 910B1 有多少个 AI Core、多少个 AIC、多少个 AIV？
3. L1 Buffer 和 L2 Cache 分别在哪里？
4. `C = A × B` 时，A、B、C 分别放在哪一块存储？
5. 分离模式下，一组 AI Core 里有几个 Scalar？它们分别调度哪些单元？
6. Vector 的结果写回 Global Memory 时，由哪个单元搬运？Cube 的结果从 L0C 送出时，由哪个单元搬运？
7. FixPipe 做随路量化时，参数放在哪块存储里？2201 上这块存储有多大？

### 答案

1. AIV 就是 AI Vector，是向量计算核。矩阵乘由 AIC，也就是 AI Cube 完成。
2. 24 个 AI Core，24 个 AIC，48 个 AIV。
3. L1 Buffer 在每个 AIC 内部。L2 Cache 在 AI Core 之外。
4. A 在 L0A，B 在 L0B，C 在 L0C。
5. 3 个。AIC 的 Scalar 调度 Cube、MTE1、MTE2 和 FixPipe。每个 AIV 的 Scalar 调度 Vector、MTE2 和 MTE3。
6. Vector 结果由 MTE3 从 Unified Buffer 送回 Global Memory。Cube 结果由 FixPipe 从 L0C 送到 Global Memory 或 L1。
7. 放在 Fixpipe Buffer。2201 上容量为 2KB。

## 进度

- [x] 芯片级位置：AI Core 阵列、AI CPU、L2、Global Memory
- [x] AIC 与 AIV 的分工，以及分离模式和耦合模式
- [x] 910B 与 Atlas A3 各型号的 AI Core 数量
- [x] L1 Buffer 与 L2 Cache 的位置
- [x] L0A、L0B、L0C 与 `C = A × B` 的对应关系
- [x] Scalar 在 AIC 和 AIV 内的位置
- [x] MTE1、MTE2、MTE3 与 FixPipe 的搬运方向
- [x] FixPipe 的硬件位置、流水和 Fixpipe Buffer
