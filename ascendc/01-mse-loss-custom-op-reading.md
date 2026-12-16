# 01 · 读懂一份 AscendC 自定义算子工程：以 MseLoss 为例

```text
本次讲解位置
章节：ascendc
小节：自定义算子工程怎么读、怎么写
知识点：目录分工、Host/Kernel 握手、tiling、workspace、双缓冲 ProcessElementwise
上次：ascendc/README.md 的 CPU 孪生环境；ascend-ai-compiler/20-aicore-internals.md 的 AIC/AIV
下次：ProcessReduce 的核内累加、单核写回，以及多核 token / 64B 槽
PTX：不涉及；本讲停留在 AscendC 工程结构和 910B 向量核数据通路
```

## 为什么现在讲这个

`add_custom` 展示了一段 kernel 能在 CPU 孪生里执行。CANN 自定义算子工程还要把一次调用拆成 Host 计划和 Device 计算：Host 决定输出 shape、开几个核、走哪条 kernel、workspace 多大；Kernel 按这份计划把 HBM 数据搬进 UB，算完写回。两份代码靠 `MseLossTilingData`、`tilingKey` 和 workspace 布局交接。这三样必须是同一份计划，打包成功只说明工程编出来了，上板结果仍取决于 Host 写出的核数、路径和 workspace 与 kernel 读取的是否一致。

本讲用当前的 `MseLoss_problem_3350_template` 当完整样本。工程源码会继续改；下面的 tiling 公式、workspace 字节数和 kernel 路径，以 2026-12-16 读到的这版为准。CPU 复算脚本在 [`code/mse_loss_trace.py`](code/mse_loss_trace.py)。

## 1. 先建立心智模型

一次 MseLoss 调用可以看成四段：

```text
应用程序
  把 self / target 放到 HBM，准备 out
        │
        ▼
op_host
  InferShape 决定 out 的 shape
  Tiling 决定 cores、tilingKey、TilingData、workspace 大小
        │
        ▼
运行时
  按 workspace 大小分配设备内存
  按 tilingKey 启动对应 kernel，blockDim = cores
        │
        ▼
op_kernel
  每个 AIV 领取自己的元素段
  HBM -> UB 计算 -> 写回 out
  多核 reduce 时，中间结果先落到 workspace
```

几个词先钉死：

| 名字 | 它是什么 | 它管什么 |
|---|---|---|
| `op_host` | CPU 上的 C++ | 登记算子、推输出 shape、做 tiling |
| `op_kernel` | AI Core 上的 AscendC | 搬数、计算、写回 |
| GM / HBM | 设备全局内存 | 放输入、输出，以及 workspace |
| UB | 每个 AIV 自己的片上缓冲，2201 上为 192KB | 当前 tile 的计算现场 |
| workspace | Host 按 tiling 额外申请的一块 HBM | 多核 reduce 的中间值和同步 token |
| tiling | Host 写出的运行计划 | 核数、路径、参数、workspace 大小 |
| `reduction` | 算子属性，默认 1 | `0` 逐元素，`1` mean，`2` sum |

`ge::` 是 Graph Engine 命名空间，提供 `DT_FLOAT`、`FORMAT_ND`、`GRAPH_SUCCESS` 这类图上的公共类型。`gert::` 是运行时上下文，提供 `InferShapeContext`、`TilingContext`、`Shape`。

## 2. 工程里每个目录干什么

```text
MseLoss 工程
├── CMakeLists.txt / build.sh     编 RUN 包
├── op_host/                      Host：def / infershape / tiling
├── op_kernel/                    Device：入口 + 计算类
├── samples/                      第一个测试点、golden、比对
├── examples/                     上板 aclnn 调用
└── tests/ut/                     Host tiling UT + CPU kernel UT
```

实现和优化时，契约文件通常保持不动：`mse_loss_def.cpp` 固定输入输出、dtype、属性和芯片；`mse_loss_infershape.cpp` 固定输出 shape。真正改性能的是 `mse_loss_tiling.cpp` 和 `op_kernel`。

打包路径是 `bash build.sh`：cmake 后依次 `all -> binary -> package -> install`。产物展开到 `build/packages/vendors/mse_loss_custom`。本地 example 不跑 `.run` 安装脚本，而是设置：

```bash
export ASCEND_CUSTOM_OPP_PATH=.../build/packages/vendors/mse_loss_custom
export LD_LIBRARY_PATH=.../op_api/lib:$ASCEND_HOME_PATH/lib64
```

然后走两段式 aclnn：先 `aclnnMseLossGetWorkspaceSize`，再按返回大小申请 workspace，最后 `aclnnMseLoss`。

## 3. Host 怎么读

阅读顺序：`def` → `infershape` → `tiling`。

`def` 声明两个输入、一个输出、`reduction` 默认 1，dtype 为 fp16/fp32，芯片 `ascend910b`。

`infershape` 只推输出 shape：

- `reduction == 0`：`out` 与输入同形；标量升成 `[1]`
- 否则：`out` 固定 `[1]`

`tiling` 的主函数交出 4 样东西：`SetBlockDim(cores)`、`SetTilingKey`、`MseLossTilingData`、workspace 字节数。

当前选核用代价模型，核数上限是 910B3 的 40 个 AIV：

```text
reduce:      cost(b) = 0.22*b + 2.5 + bytes/(47500*b)     bytes = N * esize * 2
elementwise: cost(b) = 0.22*b + bytes/(47500*b)           bytes = N * esize * 3
```

`tilingKey`：

| key | dtype | 路径 | kernel 实例 |
|---|---|---|---|
| 0 | half | 逐元素 | `MseLoss<half, false>` |
| 1 | float | 逐元素 | `MseLoss<float, false>` |
| 2 | half | reduce | `MseLoss<half, true>` |
| 3 | float | reduce | `MseLoss<float, true>` |

`MseLossTilingData` 里的 `= 0`、`= 1` 是结构体默认初值。正常路径上 Host 每次都会覆盖这些字段。Kernel 当前真正读取的是 `totalNum`、`cores`、`scale`。`blockFactor`、`ubFactor` 会被填上，切数据时 kernel 自己按 `cores` 和 32B 对齐再算。

## 4. Kernel 怎么读

`mse_loss.cpp` 是 launch 入口。它 `#include "mse_loss.h"`，按 `schMode` 创建 `MseLoss<T, REDUCE>`，然后 `Init` + `Process`。计算类的声明和实现都在 `mse_loss.h` 里，函数是 `inline`。CMake 只收集 `.cpp`，头文件实现靠 include 编进去。

最后一行 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` 表示只开 Vector 核。`SetBlockDim(10)` 会启动 10 个 AIV。纯 Cube 写成 `KERNEL_TYPE_AIC_ONLY`。910B 上 Cube+Vector 常用 `KERNEL_TYPE_MIX_AIC_1_2`：`SetBlockDim(10)` 会开 10 个 AIC 和 20 个 AIV。不同 tilingKey 可以再用 `KERNEL_TASK_TYPE(key, type)` 覆盖。模板编程还应在 `tiling_key.h` 里用 `ASCENDC_TPL_KERNEL_TYPE_SEL` 声明核类型。

910B3 上常见核数是 AIC=20、AIV=40。本题现在是纯向量路径，tiling 上限按 40 个 AIV 来。

`Init` 做四件事：读 tiling、用 `GetBlockIdx()` 拿核号、按 32B 对齐把元素段分给各核、从 UB 划队列。`Process` 按编译期 `REDUCE` 走进 `ProcessElementwise` 或 `ProcessReduce`。

## 5. ProcessElementwise 与双缓冲

`reduction == 0` 时，每个核只处理 `[start_, start_+count_)`，对每个位置算 `(self-target)^2` 并写回 `out`。

循环结构是：

1. 先 `IssueLoad` 第一块。
2. 若还有下一块，先 `IssueLoad` 下一块。
3. `DeQue` 等到当前块进入 UB。
4. float 直接 `Sub` 再 `Mul`；half 先升到 fp32，算完再 `CAST_RINT` 回去。
5. `StoreT` 写回，推进到下一块。

`IssueLoad` 是软件函数。里面的 `DataCopy` / `DataCopyPad` 由 MTE2 异步执行。`IssueLoad` 返回时数据通常还在搬，等待发生在 `DeQue`。

双缓冲靠两件事同时成立：

- `BUFFER_NUM = 2`，输入输出队列各有两块 tile 大小的 UB
- 循环里先预取下一块，再计算当前块

`BUFFER_NUM = 2` 让当前块占用其中一块 UB 计算时，下一块可以落到另一块 UB。`BUFFER_NUM = 1` 时队列只有一块 tile，下一块要等当前块 `FreeTensor` 之后才能加载，搬运和计算按块串行。

## 6. 完整源码

下面按阅读顺序给出当前完整文件。kernel 入口依赖这些头文件和 `mse_loss.h`。

### 6.1 `op_host/mse_loss_def.cpp`

```cpp
/*!
 * \file mse_loss_def.cpp
 * \brief MseLoss 算子定义
 */
#include "register/op_def_registry.h"

namespace ops {
class MseLoss : public OpDef {
public:
    explicit MseLoss(const char* name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("target")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("reduction")
            .AttrType(OPTIONAL)
            .Int(1);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(MseLoss);
} // namespace ops
```

### 6.2 `op_host/mse_loss_infershape.cpp`

```cpp
/*!
 * \file mse_loss_infershape.cpp
 * \brief MseLoss 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeMseLoss(gert::InferShapeContext* context)
{
    const gert::Shape* in_shape = context->GetInputShape(0);
    if (in_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* output_shape = context->GetOutputShape(0);
    if (output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t reduction = 1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* rPtr = attrs->GetAttrPointer<int64_t>(0);
        if (rPtr != nullptr) {
            reduction = *rPtr;
        }
    }
    if (reduction == 0) {
        *output_shape = *in_shape;
        if (output_shape->GetDimNum() == 0) {
            output_shape->SetDimNum(1);
            output_shape->SetDim(0, 1);
        }
    } else {
        output_shape->SetDimNum(1);
        output_shape->SetDim(0, 1);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MseLoss).InferShape(InferShapeMseLoss);

} // namespace ops
```

### 6.3 `op_kernel/mse_loss_tiling_data.h`

```cpp
/*!
 * \file mse_loss_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _MSELOSS_TILING_DATA_H_
#define _MSELOSS_TILING_DATA_H_

#include <cstdint>

struct MseLossTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每核基础元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    int64_t cores = 1;        // 参与计算的核数
    float scale = 1.0f;       // 缩减时的最终缩放系数
    int32_t reserved = 0;
};
#endif
```

### 6.4 `op_kernel/mse_loss_tiling_key.h`

```cpp
/*!
 * \file mse_loss_tiling_key.h
 * \brief Tiling 模板参数定义
 */

#ifndef __MSELOSS_TILING_KEY_H__
#define __MSELOSS_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define MSELOSS_TPL_SCH_MODE_0 0
#define MSELOSS_TPL_SCH_MODE_1 1
#define MSELOSS_TPL_SCH_MODE_2 2
#define MSELOSS_TPL_SCH_MODE_3 3

ASCENDC_TPL_ARGS_DECL(
    MseLoss,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST, MSELOSS_TPL_SCH_MODE_0, MSELOSS_TPL_SCH_MODE_1,
        MSELOSS_TPL_SCH_MODE_2, MSELOSS_TPL_SCH_MODE_3));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, MSELOSS_TPL_SCH_MODE_0, MSELOSS_TPL_SCH_MODE_1,
        MSELOSS_TPL_SCH_MODE_2, MSELOSS_TPL_SCH_MODE_3)));

#endif
```

### 6.5 `op_host/mse_loss_tiling.cpp`

```cpp
/*!
 * \file mse_loss_tiling.cpp
 * \brief MseLoss 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/mse_loss_tiling_data.h"
#include "../op_kernel/mse_loss_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr int64_t FIXED_AIV_CORE_NUM = 40;
constexpr uint64_t FALLBACK_UB_SIZE = 196352;
constexpr int64_t MS_TILE = 4096;
constexpr double BLOCK_COST_US = 0.22;
constexpr double BARRIER_COST_US = 2.5;
constexpr double CORE_BW_BYTES_US = 47500.0;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    ubSize = FALLBACK_UB_SIZE;
    coreNum = FIXED_AIV_CORE_NUM;
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        uint64_t probedUb = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, probedUb);
        if (probedUb >= 65536ULL && probedUb <= 262144ULL) {
            ubSize = probedUb;
        }
    }
    (void)context;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context, size_t bytes)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = bytes;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MseLossTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = FALLBACK_UB_SIZE;
    int64_t coreNum = FIXED_AIV_CORE_NUM;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    (void)ubSize;
    (void)coreNum;

    const gert::StorageShape* selfShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfShapePtr);
    const gert::Shape& selfShape = EnsureNotScalar(selfShapePtr->GetStorageShape());
    int64_t totalNum = selfShape.GetShapeSize();
    if (totalNum < 0) {
        totalNum = 0;
    }

    int64_t reduction = 1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* rPtr = attrs->GetAttrPointer<int64_t>(0);
        if (rPtr != nullptr) {
            reduction = *rPtr;
        }
    }
    bool isReduce = (reduction != 0);

    auto inputDesc = context->GetInputDesc(0);
    bool isHalf = (inputDesc != nullptr &&
        (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16));
    int64_t alignElem = isHalf ? 16 : 8;
    int64_t totalBlocks = CeilDiv(totalNum, alignElem);

    int64_t maxCores = totalBlocks < FIXED_AIV_CORE_NUM ? totalBlocks : FIXED_AIV_CORE_NUM;
    if (maxCores < 1) {
        maxCores = 1;
    }
    int64_t esize = isHalf ? 2 : 4;
    int64_t cores = 1;
    if (isReduce) {
        double bytes = static_cast<double>(totalNum) * static_cast<double>(esize) * 2.0;
        double bestCost = BLOCK_COST_US + bytes / CORE_BW_BYTES_US;
        int64_t bestB = 1;
        for (int64_t b = 2; b <= maxCores; ++b) {
            double cost = BLOCK_COST_US * static_cast<double>(b) + BARRIER_COST_US +
                bytes / (CORE_BW_BYTES_US * static_cast<double>(b));
            if (cost < bestCost) {
                bestCost = cost;
                bestB = b;
            }
        }
        cores = bestB;
    } else {
        double bytes = static_cast<double>(totalNum) * static_cast<double>(esize) * 3.0;
        double bestCost = 1e30;
        int64_t bestB = 1;
        for (int64_t b = 1; b <= maxCores; ++b) {
            double cost = BLOCK_COST_US * static_cast<double>(b) +
                bytes / (CORE_BW_BYTES_US * static_cast<double>(b));
            if (cost < bestCost) {
                bestCost = cost;
                bestB = b;
            }
        }
        cores = bestB;
    }

    int64_t wsBytes = 0;
    if (isReduce && cores > 1) {
        wsBytes = (cores + 1) * 64;
    }
    OP_CHECK_IF(
        GetWorkspaceSize(context, static_cast<size_t>(wsBytes)) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    MseLossTilingData* tiling = context->GetTilingData<MseLossTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = CeilDiv(totalNum, cores);
    tiling->ubFactor = MS_TILE;
    tiling->cores = cores;
    float scale = 1.0f;
    if (isReduce && reduction == 1 && totalNum > 0) {
        scale = 1.0f / static_cast<float>(totalNum);
    }
    tiling->scale = scale;

    context->SetBlockDim(static_cast<uint32_t>(cores));

    uint64_t tilingKey;
    if (isReduce) {
        tilingKey = isHalf ? GET_TPL_TILING_KEY(MSELOSS_TPL_SCH_MODE_2)
                           : GET_TPL_TILING_KEY(MSELOSS_TPL_SCH_MODE_3);
    } else {
        tilingKey = isHalf ? GET_TPL_TILING_KEY(MSELOSS_TPL_SCH_MODE_0)
                           : GET_TPL_TILING_KEY(MSELOSS_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMseLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct MseLossCompileInfo {};

IMPL_OP_OPTILING(MseLoss).Tiling(MseLossTilingFunc).TilingParse<MseLossCompileInfo>(TilingParseForMseLoss);

} // namespace optiling
```

### 6.6 `op_kernel/mse_loss.cpp`

```cpp
/*!
 * \file mse_loss.cpp
 * \brief MseLoss 算子 kernel 入口
 */

#include "mse_loss.h"

enum class MseLossTilingKey : uint32_t
{
    TILING_KEY_MSELOSS_MODE_0 = 0,
    TILING_KEY_MSELOSS_MODE_1 = 1,
    TILING_KEY_MSELOSS_MODE_2 = 2,
    TILING_KEY_MSELOSS_MODE_3 = 3,
};

template <uint32_t schMode>
__global__ __aicore__ void mse_loss(GM_ADDR self, GM_ADDR target, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MseLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(MseLossTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(MseLossTilingKey::TILING_KEY_MSELOSS_MODE_0)) {
        NsMseLoss::MseLoss<half, false> op;
        op.Init(self, target, out, workspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(MseLossTilingKey::TILING_KEY_MSELOSS_MODE_1)) {
        NsMseLoss::MseLoss<float, false> op;
        op.Init(self, target, out, workspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(MseLossTilingKey::TILING_KEY_MSELOSS_MODE_2)) {
        NsMseLoss::MseLoss<half, true> op;
        op.Init(self, target, out, workspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(MseLossTilingKey::TILING_KEY_MSELOSS_MODE_3)) {
        NsMseLoss::MseLoss<float, true> op;
        op.Init(self, target, out, workspace, &tilingData);
        op.Process();
    }
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
}
```

### 6.7 `op_kernel/mse_loss.h`

```cpp
/*!
 * \file mse_loss.h
 * \brief MseLoss 算子 kernel 类定义
 */

#ifndef MSELOSS_H
#define MSELOSS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mse_loss_tiling_data.h"
#include "mse_loss_tiling_key.h"

namespace NsMseLoss {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t MS_TILE = 4096;
constexpr int32_t MS_RES_BUF = 64;

template <typename T, bool REDUCE>
class MseLoss {
public:
    __aicore__ inline MseLoss() {};

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR target, GM_ADDR out, GM_ADDR workspace,
        const MseLossTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline int32_t AlignLen(int32_t len) const;
    __aicore__ inline void LoadT(const LocalTensor<T>& dst, const GlobalTensor<T>& gm,
        int64_t gmOff, int32_t len, int32_t alignedLen);
    __aicore__ inline void StoreT(const GlobalTensor<T>& gm, int64_t gmOff,
        const LocalTensor<T>& src, int32_t len, int32_t alignedLen);
    __aicore__ inline void IssueLoad(int64_t gmOff, int32_t len, int32_t alignedLen);
    __aicore__ inline void ProcessElementwise();
    __aicore__ inline void ProcessReduce();
    __aicore__ inline void StoreOne(float val);
    __aicore__ inline int32_t ReadToken();

    __aicore__ inline void SyncMTE2ToS();
    __aicore__ inline void SyncSToMTE2();
    __aicore__ inline void SyncSToMTE3();
    __aicore__ inline void SyncMTE3ToS();
    __aicore__ inline void SyncVToS();
    __aicore__ inline void SyncVToMTE3();
    __aicore__ inline void SyncSToV();

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    TBuf<QuePosition::VECCALC> calcBuf_;
    TBuf<QuePosition::VECCALC> syncBuf_;
    TBuf<QuePosition::VECCALC> singleBuf_;

    GlobalTensor<T> selfGm_;
    GlobalTensor<T> targetGm_;
    GlobalTensor<T> outGm_;
    GlobalTensor<float> wsGm_;
    GlobalTensor<int32_t> syncGm_;

    int64_t total_ = 0;
    int64_t cores_ = 1;
    int64_t start_ = 0;
    int64_t count_ = 0;
    int64_t blockIdx_ = 0;
    int64_t alignElem_ = 8;
    int64_t syncOff_ = 0;
    float scale_ = 1.0f;
    int32_t reduceCnt_ = MS_TILE;
    int32_t offTmp1_ = 0;
    int32_t offTmp2_ = 0;
    int32_t offWork_ = 0;
    int32_t offRes_ = 0;
};

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::SyncMTE2ToS()
{
    event_t e = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(e);
    WaitFlag<HardEvent::MTE2_S>(e);
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::SyncSToMTE2()
{
    event_t e = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_MTE2));
    SetFlag<HardEvent::S_MTE2>(e);
    WaitFlag<HardEvent::S_MTE2>(e);
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::SyncSToMTE3()
{
    event_t e = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(e);
    WaitFlag<HardEvent::S_MTE3>(e);
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::SyncMTE3ToS()
{
    event_t e = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(e);
    WaitFlag<HardEvent::MTE3_S>(e);
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::SyncVToS()
{
    event_t e = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(e);
    WaitFlag<HardEvent::V_S>(e);
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::SyncVToMTE3()
{
    event_t e = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(e);
    WaitFlag<HardEvent::V_MTE3>(e);
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::SyncSToV()
{
    event_t e = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(e);
    WaitFlag<HardEvent::S_V>(e);
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::Init(GM_ADDR self, GM_ADDR target, GM_ADDR out,
    GM_ADDR workspace, const MseLossTilingData* td)
{
    total_ = td->totalNum;
    cores_ = td->cores;
    scale_ = td->scale;
    if (cores_ < 1) {
        cores_ = 1;
    }
    if (total_ < 0) {
        total_ = 0;
    }
    blockIdx_ = GetBlockIdx();
    if (blockIdx_ < 0) {
        blockIdx_ = 0;
    }
    if (blockIdx_ >= cores_) {
        blockIdx_ = cores_ - 1;
    }
    alignElem_ = static_cast<int64_t>(32 / sizeof(T));

    int64_t totalBlocks = (total_ + alignElem_ - 1) / alignElem_;
    int64_t base = totalBlocks / cores_;
    int64_t rem = totalBlocks % cores_;
    int64_t bStart = blockIdx_ * base + (blockIdx_ < rem ? blockIdx_ : rem);
    int64_t bCount = base + (blockIdx_ < rem ? 1 : 0);
    start_ = bStart * alignElem_;
    int64_t end = start_ + bCount * alignElem_;
    if (end > total_) {
        end = total_;
    }
    if (start_ > total_) {
        start_ = total_;
    }
    count_ = end > start_ ? end - start_ : 0;

    selfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(self), total_ > 0 ? total_ : 1);
    targetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(target), total_ > 0 ? total_ : 1);
    if constexpr (REDUCE) {
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out), 1);
    } else {
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out), total_ > 0 ? total_ : 1);
    }

    if constexpr (REDUCE) {
        int64_t maxCount = (base + (rem > 0 ? 1 : 0)) * alignElem_;
        if (maxCount > MS_TILE) {
            maxCount = MS_TILE;
        }
        int32_t rc = static_cast<int32_t>(((maxCount + 63) / 64) * 64);
        if (rc < 64) {
            rc = 64;
        }
        if (rc > MS_TILE) {
            rc = MS_TILE;
        }
        reduceCnt_ = rc;

        if constexpr (IsSameType<T, float>::value) {
            offTmp1_ = MS_TILE;
            offTmp2_ = MS_TILE;
            offWork_ = 2 * MS_TILE;
            offRes_ = 3 * MS_TILE;
        } else {
            offTmp1_ = MS_TILE;
            offTmp2_ = 2 * MS_TILE;
            offWork_ = 3 * MS_TILE;
            offRes_ = 4 * MS_TILE;
        }
        int32_t calcFloats = offRes_ + MS_RES_BUF;
        pipe_.InitBuffer(calcBuf_, static_cast<uint32_t>(calcFloats * sizeof(float)));
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, static_cast<uint32_t>(MS_TILE * sizeof(T)));
        pipe_.InitBuffer(inQueueY_, BUFFER_NUM, static_cast<uint32_t>(MS_TILE * sizeof(T)));
        pipe_.InitBuffer(singleBuf_, 64);
        if (cores_ > 1) {
            __gm__ uint8_t* wsBase = reinterpret_cast<__gm__ uint8_t*>(GetSysWorkSpacePtr());
            syncOff_ = cores_ * 64;
            syncGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(wsBase), cores_ * 16 + 16);
            pipe_.InitBuffer(syncBuf_, 64);
        }
    } else {
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, static_cast<uint32_t>(MS_TILE * sizeof(T)));
        pipe_.InitBuffer(inQueueY_, BUFFER_NUM, static_cast<uint32_t>(MS_TILE * sizeof(T)));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, static_cast<uint32_t>(MS_TILE * sizeof(T)));
        if constexpr (!IsSameType<T, float>::value) {
            pipe_.InitBuffer(calcBuf_, static_cast<uint32_t>(2 * MS_TILE * sizeof(float)));
        }
    }
    (void)workspace;
}

template <typename T, bool REDUCE>
__aicore__ inline int32_t MseLoss<T, REDUCE>::AlignLen(int32_t len) const
{
    int32_t a = static_cast<int32_t>((static_cast<int64_t>(len) + alignElem_ - 1) / alignElem_ * alignElem_);
    return a;
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::LoadT(const LocalTensor<T>& dst, const GlobalTensor<T>& gm,
    int64_t gmOff, int32_t len, int32_t alignedLen)
{
    if (len == alignedLen) {
        DataCopy(dst, gm[gmOff], static_cast<uint32_t>(len));
    } else {
        uint32_t bytes = static_cast<uint32_t>(len) * static_cast<uint32_t>(sizeof(T));
        uint8_t rpad = static_cast<uint8_t>(alignedLen - len);
        DataCopyExtParams copyParams{1, bytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, rpad, static_cast<T>(0.0f)};
        DataCopyPad(dst, gm[gmOff], copyParams, padParams);
    }
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::StoreT(const GlobalTensor<T>& gm, int64_t gmOff,
    const LocalTensor<T>& src, int32_t len, int32_t alignedLen)
{
    if (len == alignedLen) {
        DataCopy(gm[gmOff], src, static_cast<uint32_t>(len));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(len) * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(gm[gmOff], src, copyParams);
    }
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::IssueLoad(int64_t gmOff, int32_t len, int32_t alignedLen)
{
    LocalTensor<T> xL = inQueueX_.AllocTensor<T>();
    LoadT(xL, selfGm_, gmOff, len, alignedLen);
    inQueueX_.EnQue(xL);
    LocalTensor<T> yL = inQueueY_.AllocTensor<T>();
    LoadT(yL, targetGm_, gmOff, len, alignedLen);
    inQueueY_.EnQue(yL);
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::ProcessElementwise()
{
    if (count_ <= 0) {
        return;
    }
    LocalTensor<float> xf;
    LocalTensor<float> yf;
    if constexpr (!IsSameType<T, float>::value) {
        xf = calcBuf_.Get<float>()[0];
        yf = calcBuf_.Get<float>()[MS_TILE];
    }

    int64_t pos = 0;
    int64_t rem = count_;
    int32_t curLen = static_cast<int32_t>(rem < MS_TILE ? rem : MS_TILE);
    int32_t curAl = AlignLen(curLen);
    IssueLoad(start_, curLen, curAl);

    while (rem > 0) {
        int64_t nextPos = pos + curLen;
        int64_t nextRem = rem - curLen;
        int32_t nextLen = 0;
        int32_t nextAl = 0;
        if (nextRem > 0) {
            nextLen = static_cast<int32_t>(nextRem < MS_TILE ? nextRem : MS_TILE);
            nextAl = AlignLen(nextLen);
            IssueLoad(start_ + nextPos, nextLen, nextAl);
        }

        LocalTensor<T> xL = inQueueX_.DeQue<T>();
        LocalTensor<T> yL = inQueueY_.DeQue<T>();
        LocalTensor<T> oL = outQueueY_.AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            Sub(oL, xL, yL, curAl);
            Mul(oL, oL, oL, curAl);
        } else {
            Cast(xf, xL, RoundMode::CAST_NONE, curAl);
            Cast(yf, yL, RoundMode::CAST_NONE, curAl);
            Sub(xf, xf, yf, curAl);
            Mul(xf, xf, xf, curAl);
            Cast(oL, xf, RoundMode::CAST_RINT, curAl);
        }
        outQueueY_.EnQue(oL);
        inQueueX_.FreeTensor(xL);
        inQueueY_.FreeTensor(yL);

        LocalTensor<T> oD = outQueueY_.DeQue<T>();
        StoreT(outGm_, start_ + pos, oD, curLen, curAl);
        outQueueY_.FreeTensor(oD);

        pos = nextPos;
        rem = nextRem;
        curLen = nextLen;
        curAl = nextAl;
    }
}

template <typename T, bool REDUCE>
__aicore__ inline int32_t MseLoss<T, REDUCE>::ReadToken()
{
    __gm__ uint8_t* baseByte = reinterpret_cast<__gm__ uint8_t*>(GetSysWorkSpacePtr());
    __gm__ int32_t* tok = reinterpret_cast<__gm__ int32_t*>(baseByte + syncOff_);
    uintptr_t lineAddr = reinterpret_cast<uintptr_t>(tok) & ~static_cast<uintptr_t>(63);
    dcci(reinterpret_cast<__gm__ uint64_t*>(lineAddr), cache_line_t::SINGLE_CACHE_LINE,
        dcci_dst_t::CACHELINE_OUT);
    return *reinterpret_cast<volatile __gm__ int32_t*>(tok);
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::StoreOne(float val)
{
    DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    if constexpr (IsSameType<T, float>::value) {
        LocalTensor<float> r = singleBuf_.Get<float>();
        r.SetValue(0, val);
        SyncSToMTE3();
        DataCopyPad(outGm_[0], r, cp);
        SyncMTE3ToS();
    } else {
        LocalTensor<float> r = singleBuf_.Get<float>();
        r.SetValue(0, val);
        SyncSToV();
        LocalTensor<half> oh = singleBuf_.Get<half>()[16];
        Cast(oh, r, RoundMode::CAST_RINT, 1);
        SyncVToMTE3();
        DataCopyPad(outGm_[0], oh, cp);
        SyncMTE3ToS();
    }
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::ProcessReduce()
{
    LocalTensor<float> acc = calcBuf_.Get<float>()[0];
    LocalTensor<float> tmp = calcBuf_.Get<float>()[offTmp1_];
    LocalTensor<float> work = calcBuf_.Get<float>()[offWork_];
    LocalTensor<float> res = calcBuf_.Get<float>()[offRes_];
    Duplicate(acc, 0.0f, reduceCnt_);

    if (count_ > 0) {
        int64_t pos = 0;
        int64_t rem = count_;
        int32_t curLen = static_cast<int32_t>(rem < MS_TILE ? rem : MS_TILE);
        int32_t curAl = AlignLen(curLen);
        IssueLoad(start_, curLen, curAl);

        while (rem > 0) {
            int64_t nextPos = pos + curLen;
            int64_t nextRem = rem - curLen;
            int32_t nextLen = 0;
            int32_t nextAl = 0;
            if (nextRem > 0) {
                nextLen = static_cast<int32_t>(nextRem < MS_TILE ? nextRem : MS_TILE);
                nextAl = AlignLen(nextLen);
                IssueLoad(start_ + nextPos, nextLen, nextAl);
            }
            LocalTensor<T> xL = inQueueX_.DeQue<T>();
            LocalTensor<T> yL = inQueueY_.DeQue<T>();
            if constexpr (IsSameType<T, float>::value) {
                Sub(tmp, xL, yL, curAl);
                Mul(tmp, tmp, tmp, curAl);
                Add(acc, acc, tmp, curAl);
            } else {
                LocalTensor<float> xf = calcBuf_.Get<float>()[offTmp1_];
                LocalTensor<float> yf = calcBuf_.Get<float>()[offTmp2_];
                Cast(xf, xL, RoundMode::CAST_NONE, curAl);
                Cast(yf, yL, RoundMode::CAST_NONE, curAl);
                Sub(xf, xf, yf, curAl);
                Mul(xf, xf, xf, curAl);
                Add(acc, acc, xf, curAl);
            }
            inQueueX_.FreeTensor(xL);
            inQueueY_.FreeTensor(yL);
            pos = nextPos;
            rem = nextRem;
            curLen = nextLen;
            curAl = nextAl;
        }
    }

    int32_t gen = 0;
    if constexpr (REDUCE) {
        if (cores_ > 1) {
            gen = ReadToken();
        }
    }
    ReduceSum<float>(res, acc, work, reduceCnt_);
    SyncVToS();
    float val = res.GetValue(0);

    if (cores_ == 1) {
        StoreOne(val * scale_);
        return;
    }

    int32_t nextGen = gen + 1;
    LocalTensor<float> wf = syncBuf_.Get<float>();
    LocalTensor<int32_t> wi = syncBuf_.Get<int32_t>();
    wf.SetValue(0, val);
    wi.SetValue(1, nextGen);
    SyncSToMTE3();
    DataCopyExtParams cp8{1, 8, 0, 0, 0};
    DataCopyPad(syncGm_[blockIdx_ * 16], wi, cp8);
    SyncMTE3ToS();

    if (blockIdx_ != 0) {
        return;
    }

    __gm__ uint8_t* wsBase = reinterpret_cast<__gm__ uint8_t*>(GetSysWorkSpacePtr());
    float total = 0.0f;
    while (true) {
        bool allReady = true;
        float sum = 0.0f;
        for (int64_t i = 0; i < cores_; ++i) {
            __gm__ uint8_t* slot = wsBase + i * 64;
            uintptr_t la = reinterpret_cast<uintptr_t>(slot) & ~static_cast<uintptr_t>(63);
            dcci(reinterpret_cast<__gm__ uint64_t*>(la), cache_line_t::SINGLE_CACHE_LINE,
                dcci_dst_t::CACHELINE_OUT);
            int32_t rv = *reinterpret_cast<volatile __gm__ int32_t*>(slot + 4);
            if (rv != nextGen) {
                allReady = false;
                break;
            }
            sum += *reinterpret_cast<volatile __gm__ float*>(slot);
        }
        if (allReady) {
            total = sum;
            break;
        }
    }
    wi.SetValue(0, nextGen);
    SyncSToMTE3();
    DataCopyExtParams cp4{1, 4, 0, 0, 0};
    DataCopyPad(syncGm_[cores_ * 16], wi, cp4);
    StoreOne(total * scale_);
}

template <typename T, bool REDUCE>
__aicore__ inline void MseLoss<T, REDUCE>::Process()
{
    if constexpr (REDUCE) {
        ProcessReduce();
    } else {
        ProcessElementwise();
    }
}

} // namespace NsMseLoss
#endif // MSELOSS_H
```

### 6.8 `examples/test_aclnn_mse_loss.cpp`

`Tensor`、`check` 以及 ACL 初始化封装在工程的 `examples/sample_support.h`。下面是完整调用文件。两段式接口先问 workspace 大小，再提交 kernel。

```cpp
#include "sample_support.h"
#include "aclnn_mse_loss.h"

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input_0_0({8}, ACL_FLOAT, 32, "self.bin", true, false, root);
            Tensor input_1_0({8}, ACL_FLOAT, 32, "target.bin", true, false, root);
            Tensor output_0_0({1}, ACL_FLOAT, 4, "out.bin", false, false, root);
            int64_t attr_0 = 1LL;
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnMseLossGetWorkspaceSize(
                input_0_0.tensor,
                input_1_0.tensor,
                attr_0,
                output_0_0.tensor,
                &size,
                &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnMseLoss(workspace, size, executor, stream));
            check(aclrtSynchronizeStream(stream));
            output_0_0.save(root);
            if (workspace)
                check(aclrtFree(workspace));
        }
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
```

## 7. 具体数字：样例和两个更大的 shape

固定输入：

```text
self   = [1.0, -2.0, 3.0, 0.5, -0.5, 4.0, -1.0, 2.0]
target = [0.0, -1.0, 1.0, 0.0,  0.5, 1.0, -2.0, 0.0]
```

逐元素平方误差：

| i | self | target | diff | diff^2 |
|---|---:|---:|---:|---:|
| 0 | 1.0 | 0.0 | 1.0 | 1.00 |
| 1 | -2.0 | -1.0 | -1.0 | 1.00 |
| 2 | 3.0 | 1.0 | 2.0 | 4.00 |
| 3 | 0.5 | 0.0 | 0.5 | 0.25 |
| 4 | -0.5 | 0.5 | -1.0 | 1.00 |
| 5 | 4.0 | 1.0 | 3.0 | 9.00 |
| 6 | -1.0 | -2.0 | 1.0 | 1.00 |
| 7 | 2.0 | 0.0 | 2.0 | 4.00 |

`sum = 21.25`，`mean = 21.25 / 8 = 2.65625`。

工程样例是 float32、shape `[8]`、`reduction=1`：

```text
totalNum = 8
alignElem = 8
totalBlocks = 1
maxCores = 1
cores = 1
workspace = 0
scale = 1/8 = 0.125
blockDim = 1
tilingKey = 3
out shape = [1]
```

kernel 走 `MseLoss<float, true>`。这一核拿到 `start_=0`、`count_=8`。`ProcessReduce` 在 UB 里加总后，单核直接 `StoreOne(sum * 0.125)`，写出 `2.65625`。

float32、`N=100000`、`reduction=1`：

```text
bytes = 100000 * 4 * 2 = 800000
1 核 cost = 0.22 + 800000/47500 = 17.062105
2 核 cost = 0.44 + 2.5 + 800000/95000 = 11.361053
9 核 cost = 1.98 + 2.5 + 800000/427500 = 6.351345
10 核 cost = 2.20 + 2.5 + 800000/475000 = 6.384211
```

最优是 9 核，workspace = `(9+1)*64 = 640` 字节。切分：

```text
totalBlocks = ceil(100000/8) = 12500
base = 12500 / 9 = 1388
rem  = 12500 % 9 = 8
core0: 1389 块 -> start=0,     count=11112
core8: 1388 块 -> start=88896, count=11104
```

float32、`N=5000`、`reduction=0`：

```text
bytes = 5000 * 4 * 3 = 60000
1 核 cost = 0.22 + 60000/47500 = 1.483158
2 核 cost = 0.44 + 60000/95000 = 1.071579
3 核 cost = 0.66 + 60000/142500 = 1.081053
```

最优是 2 核。若某一核分到 5000 个元素，tile 切成 `(0,4096)` 和 `(4096,904)`。第二块 904 已是 8 的倍数，`AlignLen(904)=904`。

## 8. 和 CUDA 的对应关系

| CUDA | 这份工程里最接近的东西 |
|---|---|
| 选 kernel | tilingKey / `schMode` |
| `gridDim` | `SetBlockDim(cores)`，AIV_ONLY 时就是 AIV 个数 |
| `blockIdx` | `GetBlockIdx()` |
| kernel 参数 | `MseLossTilingData` |
| global memory | HBM / GM |
| shared memory tile | UB 里的 4096 元素 tile |
| 程序员自己 malloc 的中间显存 | workspace |

CUDA 的 thread 这一层在这里没有直接对应物。一个 AIV 用向量指令一次处理一整段 UB 数据。tiling 管的范围也比 `<<<grid, block>>>` 更大：它还要选路径、填计划、报 workspace。

## 9. 配置对不上时的现象

| 配置 | 运行时能看到的结果 |
|---|---|
| workspace 按 UB 容量去报，例如写成 192KB | 样例 `[8]`、`reduction=1` 实际 workspace 是 0 字节；多核 reduce 是 `(cores+1)*64` 字节 |
| `IssueLoad` 之后立刻读 UB | 数据仍可能在 MTE2 搬运中；`DeQue` 才等待当前块进入 UB |
| MIX_AIC_1_2 下把 `SetBlockDim` 设成 AIV 数 | 910B 上 1 个 AIC 配 2 个 AIV，`SetBlockDim(40)` 会开 40 个 AIC 和 80 个 AIV |
| Host 改了 `MseLossTilingData` 字段，kernel 仍按旧字段读 | 两边结构体布局错位，`totalNum`、`cores`、`scale` 会读到错误偏移 |
| `reduction=1` 却按逐元素路径看输出 | InferShape 给出 `[1]`，tilingKey 为 3，kernel 走 `ProcessReduce` |

## 10. 怎么验证

本机可以先跑 CPU 复算，不需要 NPU。完整脚本在 [`code/mse_loss_trace.py`](code/mse_loss_trace.py)：

```python
#!/usr/bin/env python3
"""CPU 复算：MseLoss golden、当前 tiling 选核，以及 ProcessElementwise 的 tile 切分。"""

from math import ceil


FIXED_AIV_CORE_NUM = 40
MS_TILE = 4096
BLOCK_COST_US = 0.22
BARRIER_COST_US = 2.5
CORE_BW_BYTES_US = 47500.0


def mse_loss(self, target, reduction=1):
    sq = [(float(a) - float(b)) ** 2 for a, b in zip(self, target)]
    if reduction == 0:
        return sq
    if reduction == 1:
        return [sum(sq) / len(sq)]
    return [sum(sq)]


def pick_cores(total_num, is_half, is_reduce):
    align_elem = 16 if is_half else 8
    esize = 2 if is_half else 4
    total_blocks = ceil(total_num / align_elem) if total_num > 0 else 0
    max_cores = total_blocks if total_blocks < FIXED_AIV_CORE_NUM else FIXED_AIV_CORE_NUM
    if max_cores < 1:
        max_cores = 1

    if is_reduce:
        bytes_ = float(total_num) * float(esize) * 2.0
        best_cost = BLOCK_COST_US + bytes_ / CORE_BW_BYTES_US
        best_b = 1
        for b in range(2, max_cores + 1):
            cost = BLOCK_COST_US * b + BARRIER_COST_US + bytes_ / (CORE_BW_BYTES_US * b)
            if cost < best_cost:
                best_cost = cost
                best_b = b
        cores = best_b
    else:
        bytes_ = float(total_num) * float(esize) * 3.0
        best_cost = 1e30
        best_b = 1
        for b in range(1, max_cores + 1):
            cost = BLOCK_COST_US * b + bytes_ / (CORE_BW_BYTES_US * b)
            if cost < best_cost:
                best_cost = cost
                best_b = b
        cores = best_b

    ws_bytes = (cores + 1) * 64 if is_reduce and cores > 1 else 0
    scale = 1.0 / float(total_num) if is_reduce and total_num > 0 else 1.0
    # reduction==2 uses scale=1; caller passes is_reduce only, so keep mean default here.
    return {
        "align_elem": align_elem,
        "total_blocks": total_blocks,
        "max_cores": max_cores,
        "cores": cores,
        "ws_bytes": ws_bytes,
        "scale_if_mean": scale,
        "best_cost": best_cost,
    }


def split_core(total_num, cores, block_idx, align_elem):
    total_blocks = (total_num + align_elem - 1) // align_elem
    base = total_blocks // cores
    rem = total_blocks % cores
    b_start = block_idx * base + (block_idx if block_idx < rem else rem)
    b_count = base + (1 if block_idx < rem else 0)
    start = b_start * align_elem
    end = start + b_count * align_elem
    if end > total_num:
        end = total_num
    if start > total_num:
        start = total_num
    count = end - start if end > start else 0
    return start, count


def tiles(count, tile=MS_TILE):
    pos = 0
    rem = count
    out = []
    while rem > 0:
        cur = rem if rem < tile else tile
        aligned = ((cur + 7) // 8) * 8
        out.append((pos, cur, aligned))
        pos += cur
        rem -= cur
    return out


def main():
    self = [1.0, -2.0, 3.0, 0.5, -0.5, 4.0, -1.0, 2.0]
    target = [0.0, -1.0, 1.0, 0.0, 0.5, 1.0, -2.0, 0.0]
    none = mse_loss(self, target, 0)
    mean = mse_loss(self, target, 1)
    summed = mse_loss(self, target, 2)
    print("elementwise", none)
    print("mean", mean[0])
    print("sum", summed[0])

    sample = pick_cores(8, False, True)
    print(
        "sample_tiling",
        "cores={cores} ws={ws_bytes} scale={scale_if_mean:.6f} key=3".format(**sample),
    )

    reduce_big = pick_cores(100000, False, True)
    print(
        "reduce_100000",
        "cores={cores} ws={ws_bytes} cost={best_cost:.6f}".format(**reduce_big),
    )
    start, count = split_core(100000, reduce_big["cores"], 0, 8)
    print("core0_range", start, count)
    start8, count8 = split_core(100000, reduce_big["cores"], 8, 8)
    print("core8_range", start8, count8)

    ew = pick_cores(5000, False, False)
    print("elementwise_5000", "cores={cores} cost={best_cost:.6f}".format(**ew))
    print("core_with_5000_tiles", tiles(5000))


if __name__ == "__main__":
    main()
```

```bash
python3 ascendc/code/mse_loss_trace.py
```

2026-12-16 在本机跑出的输出是：

```text
elementwise [1.0, 1.0, 4.0, 0.25, 1.0, 9.0, 1.0, 4.0]
mean 2.65625
sum 21.25
sample_tiling cores=1 ws=0 scale=0.125000 key=3
reduce_100000 cores=9 ws=640 cost=6.351345
core0_range 0 11112
core8_range 88896 11104
elementwise_5000 cores=2 cost=1.071579
core_with_5000_tiles [(0, 4096, 4096), (4096, 904, 904)]
```

NPU 数值验证需要 Linux + CANN + 910B。工程里：

```bash
source /path/to/cann/set_env.sh
DEVICE_ID=0 bash build.sh -j4 -e
```

期望 `samples/sample.py verify` 打印 `PASSED`。当前这台 macOS 没有 CANN 和 NPU，所以上面只做了静态阅读和 CPU 数学复算。

## 11. 自检

1. `reduction=0` 和 `reduction=1` 时，`out` 的 shape 分别是什么？
   答：`0` 与输入同形；`1` 为 `[1]`。

2. 样例 `[8]`、float、`reduction=1` 的 tilingKey、cores、workspace、scale 是多少？
   答：key=3，cores=1，workspace=0，scale=0.125。

3. workspace 和 UB 的差别是什么？
   答：workspace 是 Host 申请的 HBM 中间区；UB 是 AIV 片上计算缓冲。从 HBM 搬到 UB 是每次计算都要做的事，workspace 只在中间结果还要再被别的核读取时才出现。

4. 双缓冲为什么要求循环里先 `IssueLoad` 下一块，再 `DeQue` 当前块？
   答：`IssueLoad` 只提交 MTE2 异步拷贝。先提交下一块，当前块才能在另一块 UB 上计算，两块缓冲才能重叠。

5. `KERNEL_TYPE_AIV_ONLY` 时，`SetBlockDim(40)` 启动多少核？若改成 `MIX_AIC_1_2` 且 `SetBlockDim(20)` 呢？
   答：前者启动 40 个 AIV；后者启动 20 个 AIC 和 40 个 AIV。

## 下一知识点

下一讲读 `ProcessReduce`：核内 `ReduceSum`、单核 `StoreOne`，以及多核时每核 64B 槽里的 partial 与 token。
