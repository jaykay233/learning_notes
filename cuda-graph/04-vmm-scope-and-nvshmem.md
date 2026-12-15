# CUDA VMM：地址与物理页分开，以及它和 NVSHMEM 的分工

```text
本次讲解位置
章节：cuda-graph
小节：CUDA VMM 的含义、适用范围，以及和 NVSHMEM 的分工
知识点：VMM 管理单卡虚拟地址与物理页；NVSHMEM 管理多个 PE 之间的对称内存和传输
上次：03 · 几种 Graph 外壳、VMM 与 memory-saver
下次：按设备属性确认当前 GPU 是否支持 VMM
```

## 为什么现在讲这个

CUDA Graph 记录的是捕获时的虚拟地址。memory-saver 能在图继续 replay 的同时腾出物理显存，靠的是地址和物理页可以分开操作。VMM 就是提供这种分开操作的接口。它和 NVSHMEM 都会碰到“映射”这件事，但两者处理的对象不同。

## VMM 是什么

CUDA VMM 是 Virtual Memory Management，CUDA Driver 的虚拟内存接口。它把“预留地址”和“占用物理显存”分成独立步骤。

普通 `cudaMalloc` 一次给出虚拟地址，并立刻绑上物理页。这块地址和这些物理页保持绑定，直到 `cudaFree`。

VMM 的步骤是：

1. `cuMemAddressReserve` 只预留一段虚拟地址，此时还没有物理页。
2. `cuMemCreate` 单独申请物理内存，得到 allocation handle。
3. `cuMemMap` 把物理页映射到这段虚拟地址。
4. `cuMemSetAccess` 设置这段地址的读写权限。

释放时按相反方向进行：`cuMemUnmap` 解除映射，`cuMemRelease` 释放物理页，`cuMemAddressFree` 归还虚拟地址。

分配大小要对齐到 `cuMemGetAllocationGranularity` 给出的粒度。

| 能力 | 做法 | 结果 |
|---|---|---|
| 先扩地址，后补物理页 | 先 reserve 一段连续虚拟地址，用到多少再 map | 指针保持连续，物理页按需增加 |
| 卸掉物理页，地址保留 | unmap 后 release 物理页 | 原虚拟地址仍在，之后可以 map 回同一地址 |
| 跨进程共享 | 导出 allocation handle，在另一进程导入并映射 | 两个进程看到同一块物理内存 |

## 和 CUDA Graph 的关系

Graph 记录的是捕获时的虚拟地址。用 VMM 分配图相关缓冲后：

| 操作 | 物理页 | 虚拟地址 | Graph |
|---|---|---|---|
| `pause` | unmap 并释放 | 保留 | 仍按原地址 replay 所需的地址保持不变 |
| `resume` | 新物理页 map 回同一地址 | 不变 | 不必因为地址变化而重录 |

memory-saver 通过劫持分配，把图相关缓冲改走 VMM。Graph 本身仍是普通的 capture / replay。详见 [03 · 几种外壳与 VMM](./03-flavors-vmm-and-hijack.md)。

## 从哪一版 CUDA、哪些卡开始有

基础 VMM 接口从 CUDA 10.2 引入，时间早于 Blackwell。`cuMemCreate`、`cuMemAddressReserve`、`cuMemMap`、`cuMemSetAccess` 属于这一组。

设备是否支持，用属性查询：

```c
int supported = 0;
cuDeviceGetAttribute(
    &supported,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
    device);
```

`supported` 非 0 表示这张卡支持 VMM。文档还要求系统支持 UVA。A 卡、H 卡以及之后报告支持该属性的 GPU 都可以使用这组基础接口。

后来加入的能力有各自的条件：

| 能力 | 条件 |
|---|---|
| 基础 VMM：reserve / create / map / set access | CUDA 10.2 起；设备属性 `VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` 为真 |
| `CU_MEM_HANDLE_TYPE_FABRIC` | CUDA 12.4 起；多节点共享还需要 IMEX |
| multicast 对象与 `multimem` 指令 | compute capability 9.0 及以上，即 Hopper 和更新架构，包含 Blackwell |

## 和 NVSHMEM 的分工

VMM 管理一块 GPU 上的虚拟地址和物理页。NVSHMEM 让多个 GPU 按对称地址互相读写数据。

NVSHMEM 给每个 PE 一块对称堆，同一对象在各 GPU 上的偏移相同。程序用“对称地址 + PE 编号”指定数据：

- 目标在本卡，或同节点且对端内存已经映射进来时，`nvshmem_ptr` 返回可以直接 load/store 的指针。
- 目标没有映射进来时，常见于跨节点，使用 `nvshmem_put` 或 `nvshmem_get`。`quiet` 等待本 PE 已发出的传输完成，`signal` 通知对端数据已经可见。

同节点上，NVSHMEM 会把对端的对称内存映射进本 GPU 的地址空间。这一步使用内存映射。映射完成后，put、get、quiet、signal 仍由 NVSHMEM 提供。

| | CUDA VMM | NVSHMEM |
|---|---|---|
| 作用范围 | 单卡的虚拟地址与物理页 | 多个 PE 之间的对称内存与数据传输 |
| 程序看到的对象 | 本卡指针、映射和访问权限 | 对称地址、PE 编号、put / get / signal |
| 物理页能否单独装卸 | 可以，地址保持不变 | 对称堆在初始化后按通信需要保持可访问 |
| 跨卡读写 | 接口本身提供的是映射 | 映射可达时直接访存，否则走 put / get |
| 完成与同步 | 由调用方安排 | `quiet`、`signal`、barrier |

两者可以同时出现：VMM 把物理页挂到某个虚拟地址上，NVSHMEM 用对称地址找到另一块 GPU 上的数据并完成传输。一段代码若操作 reserve / map / unmap，属于 VMM；若操作 PE 之间的 put、get 和 signal，属于 NVSHMEM。

## 自测

1. `cudaMalloc` 和 VMM 在地址与物理页的绑定上有什么差别？
2. memory-saver 的 `pause` 为什么能保留 CUDA Graph 使用的地址？
3. 基础 VMM 是 Blackwell 才有的吗？用哪个属性确认当前设备支持？
4. `multimem` 要求的最低 compute capability 是多少？
5. 一段代码调用 `cuMemMap`，另一段调用 `nvshmem_int_put`，它们分别属于哪一层？

<details>
<summary>答案</summary>

1. `cudaMalloc` 一次绑定虚拟地址和物理页。VMM 先 reserve 地址，再 create 物理页，再用 map 把两者挂上，之后可以 unmap 而保留地址。
2. `pause` 释放的是物理页，虚拟地址保留。Graph 记录的是虚拟地址，所以地址可以保持不变。
3. 基础 VMM 从 CUDA 10.2 就有。用 `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` 查询，返回非 0 表示支持。
4. compute capability 9.0。
5. `cuMemMap` 属于 VMM。`nvshmem_int_put` 属于 NVSHMEM。

</details>
