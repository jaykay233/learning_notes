# NVSHMEM：put、get、quiet 与 signal 的完整例子

## 本次讲解位置

```text
本次讲解位置
章节：communication
小节：NVSHMEM 点对点传输与完成通知
知识点：用一个 2 PE 例子走完 put、quiet、signal、wait 和 get
上次：通算融合里 Producer 承担通信，以及 quiet 与 signal 的完成语义
下次：Green Context 的 SM 划分，以及通信 kernel 的驻留范围
PTX：无单一指令；设备侧调用 nvshmem_int_put、nvshmem_quiet、nvshmemx_signal_op、nvshmem_signal_wait_until、nvshmem_int_get
```

## 为什么现在讲这个

`put` 返回时，数据已经离开本地源缓冲区，到达对端可以更晚。接收方若在这时读取，可能看到尚未写完的 payload。发送方若在传输完成前覆盖源缓冲区，对端可能收到被改过的内容。

这个例子把完成确认拆成两件事：`quiet` 让发送方确认自己发出的传输已经完成；`signal` 让接收方知道对应数据已经可见。随后再用 `get` 把对端算好的结果拉回来，对照每一步的具体数值。

## 一、这个例子做什么

2 个 PE。

PE 0 准备 `source = [10, 20, 30, 40]`，用 `put` 写到 PE 1 的 `dest`。`quiet` 返回后，这 4 个整数已经在 PE 1 上。PE 0 再把 PE 1 的 `ready` 设为 1。

PE 1 等到 `ready == 1`，计算：

```text
10 + 20 = 30
30 + 30 = 60
60 + 40 = 100
```

结果写入 PE 1 的 `result[0]`，再把 PE 0 的 `done` 设为 1。

PE 0 等到 `done == 1`，用 `get` 从 PE 1 的 `result` 拉回本地 `pulled[0]`。最终 `pulled[0] == 100`。

```text
PE 0                                      PE 1
source = [10, 20, 30, 40]
put dest[0..3]  ----------------------->  dest
quiet：确认这 4 个整数已经到达
signal ready = 1  --------------------->  等待 ready == 1
                                          result[0] = 100
等待 done == 1  <----------------------  signal done = 1
get result[0]  <------------------------  result[0] = 100
pulled[0] = 100
```

## 二、完整程序

文件名：`put_get_signal.cu`

```cuda
#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

constexpr int kCount = 4;

__global__ void exchange(int *source, int *dest, int *result, int *pulled,
                         uint64_t *ready, uint64_t *done) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    int pe = nvshmem_my_pe();

    if (pe == 0) {
        source[0] = 10;
        source[1] = 20;
        source[2] = 30;
        source[3] = 40;

        // 把 PE 0 的 source[0..3] 写到 PE 1 的 dest[0..3]
        nvshmem_int_put(dest, source, kCount, 1);

        // 等到这 4 个整数已经到达 PE 1
        nvshmem_quiet();

        // 通知 PE 1：payload 已经可见
        nvshmemx_signal_op(ready, 1, NVSHMEM_SIGNAL_SET, 1);

        // 等 PE 1 算完并通知回来
        nvshmem_signal_wait_until(done, NVSHMEM_CMP_EQ, 1);

        // 从 PE 1 的 result[0] 拉回本地 pulled[0]
        nvshmem_int_get(pulled, result, 1, 1);
    } else if (pe == 1) {
        nvshmem_signal_wait_until(ready, NVSHMEM_CMP_EQ, 1);

        result[0] = dest[0] + dest[1] + dest[2] + dest[3];

        // 通知 PE 0：result 已经写好，可以 get
        nvshmemx_signal_op(done, 1, NVSHMEM_SIGNAL_SET, 0);
    }
}

int main() {
    nvshmem_init();

    int pe = nvshmem_my_pe();
    int npes = nvshmem_n_pes();
    if (npes != 2) {
        if (pe == 0) printf("need exactly 2 PEs\n");
        nvshmem_finalize();
        return 1;
    }

    cudaSetDevice(pe);

    int *source = (int *)nvshmem_malloc(kCount * sizeof(int));
    int *dest = (int *)nvshmem_malloc(kCount * sizeof(int));
    int *result = (int *)nvshmem_malloc(sizeof(int));
    int *pulled = (int *)nvshmem_malloc(sizeof(int));
    uint64_t *ready = (uint64_t *)nvshmem_malloc(sizeof(uint64_t));
    uint64_t *done = (uint64_t *)nvshmem_malloc(sizeof(uint64_t));

    cudaMemset(dest, 0, kCount * sizeof(int));
    cudaMemset(result, 0, sizeof(int));
    cudaMemset(pulled, 0, sizeof(int));
    cudaMemset(ready, 0, sizeof(uint64_t));
    cudaMemset(done, 0, sizeof(uint64_t));
    nvshmem_barrier_all();

    exchange<<<1, 1>>>(source, dest, result, pulled, ready, done);
    cudaDeviceSynchronize();
    nvshmem_barrier_all();

    if (pe == 1) {
        int host_dest[kCount];
        int host_result = 0;
        cudaMemcpy(host_dest, dest, sizeof(host_dest), cudaMemcpyDeviceToHost);
        cudaMemcpy(&host_result, result, sizeof(int), cudaMemcpyDeviceToHost);
        printf("PE 1 dest = %d %d %d %d, sum = %d\n",
               host_dest[0], host_dest[1], host_dest[2], host_dest[3], host_result);
    }

    if (pe == 0) {
        int host_pulled = 0;
        cudaMemcpy(&host_pulled, pulled, sizeof(int), cudaMemcpyDeviceToHost);
        printf("PE 0 pulled sum = %d\n", host_pulled);
    }

    nvshmem_free(source);
    nvshmem_free(dest);
    nvshmem_free(result);
    nvshmem_free(pulled);
    nvshmem_free(ready);
    nvshmem_free(done);
    nvshmem_finalize();
    return 0;
}
```

## 三、逐段对应

| 代码 | 谁执行 | 作用 | 完成之后可以做什么 |
|---|---|---|---|
| `nvshmem_int_put(dest, source, 4, 1)` | PE 0 的线程 0 | 把 4 个 int 写到 PE 1 的对称地址 `dest` | 本地 `source` 已经可以不再被这次 put 读取；对端是否可读还要等完成 |
| `nvshmem_quiet()` | PE 0 | 等待 PE 0 此前发出的通信完成 | PE 1 的 `dest` 已包含这 4 个整数；`quiet` 本身不通知 PE 1 |
| `nvshmemx_signal_op(ready, 1, NVSHMEM_SIGNAL_SET, 1)` | PE 0 | 把 PE 1 上的 `ready` 设为 1 | PE 1 看到该值后，可以读取 `dest` |
| `nvshmem_signal_wait_until(ready, NVSHMEM_CMP_EQ, 1)` | PE 1 | 等到本地 `ready` 等于 1 | 开始求和 |
| `result[0] = dest[0] + ... + dest[3]` | PE 1 | 在本地计算 | `result[0]` 为 100 |
| `nvshmemx_signal_op(done, 1, NVSHMEM_SIGNAL_SET, 0)` | PE 1 | 把 PE 0 上的 `done` 设为 1 | PE 0 看到该值后，可以拉取结果 |
| `nvshmem_signal_wait_until(done, NVSHMEM_CMP_EQ, 1)` | PE 0 | 等到本地 `done` 等于 1 | 发起 `get` |
| `nvshmem_int_get(pulled, result, 1, 1)` | PE 0 | 从 PE 1 的 `result` 读取 1 个 int | 阻塞版返回时，`pulled[0]` 已是 100 |

`nvshmem_int_put` 的第三个参数是元素个数，这里是 4 个 int。`nvshmem_putmem` 的第三个参数是字节数；同样 4 个 int 时传入 `4 * sizeof(int)`，也就是 16。

signal 对象的类型是 `uint64_t`，并且必须位于对称堆上。`ready` 由 PE 1 等待，所以更新的是 PE 1 的 `ready`。`done` 由 PE 0 等待，所以更新的是 PE 0 的 `done`。

## 四、逐步数值

| 步骤 | 执行者 | 动作 | PE 0 | PE 1 |
|---|---|---|---|---|
| 0 | 双方 | 初始化 | `ready=0`，`done=0`，`pulled=0` | `dest=[0,0,0,0]`，`ready=0`，`result=0` |
| 1 | PE 0 | 写 source | `source=[10,20,30,40]` | 不变 |
| 2 | PE 0 | put | 数据离开 source | dest 开始接收 |
| 3 | PE 0 | quiet | 确认送达 | `dest=[10,20,30,40]` |
| 4 | PE 0 | signal ready | 不变 | `ready=1` |
| 5 | PE 1 | 等待 ready | 不变 | 看到 `ready==1` |
| 6 | PE 1 | 求和 | 不变 | `result[0]=100` |
| 7 | PE 1 | signal done | `done=1` | 不变 |
| 8 | PE 0 | 等待 done 并 get | `pulled[0]=100` | `result[0]` 仍为 100 |

## 五、put 与 signal 合成一步

同一次传输可以把 put 和 signal 写在一起。对端看到这次 signal 时，这次 put 的数据已经到达。

```cuda
nvshmem_int_put_signal(dest, source, kCount, ready, 1, NVSHMEM_SIGNAL_SET, 1);
```

PE 1 的等待不变：

```cuda
nvshmem_signal_wait_until(ready, NVSHMEM_CMP_EQ, 1);
```

分开写时，`quiet` 放在 `put` 和 `signal` 之间，保证 signal 发出前 payload 已经到达。`put_signal` 保证的是：对端看到这个 signal 时，与它配对的那次 put 的数据已经到达。

若发送方还要确认本地发送缓冲区可以复用，可以在 `put_signal` 之后再调用 `quiet`。

## 六、本地复算

下面的脚本按同样的顺序模拟两个 PE 上的缓冲区和两个 signal。它检查的是协议顺序和求和结果，不调用 NVSHMEM，也不需要 GPU。

```python
#!/usr/bin/env python3

pe0 = {
    "source": [0, 0, 0, 0],
    "done": 0,
    "pulled": [0],
}
pe1 = {
    "dest": [0, 0, 0, 0],
    "ready": 0,
    "result": [0],
}

pe0["source"] = [10, 20, 30, 40]

# put：目标是 PE 1 的 dest
pe1["dest"] = list(pe0["source"])

# quiet：发送方确认送达。此时还没有通知 PE 1。
assert pe1["dest"] == [10, 20, 30, 40]
assert pe1["ready"] == 0

# signal：通知 PE 1
pe1["ready"] = 1

# PE 1 等待 ready == 1 后求和
assert pe1["ready"] == 1
total = 0
for value in pe1["dest"]:
    total += value
    print("partial", total)
pe1["result"][0] = total

# signal：通知 PE 0
pe0["done"] = 1

# PE 0 等待 done == 1 后 get
assert pe0["done"] == 1
pe0["pulled"][0] = pe1["result"][0]

print("PE 1 dest =", *pe1["dest"], ", sum =", pe1["result"][0])
print("PE 0 pulled sum =", pe0["pulled"][0])
assert pe0["pulled"][0] == 100
print("PASS")
```

预期输出：

```text
partial 10
partial 30
partial 60
partial 100
PE 1 dest = 10 20 30 40 , sum = 100
PE 0 pulled sum = 100
PASS
```

## 七、编译与运行边界

GPU 程序需要 NVSHMEM 和 2 个 PE：

```bash
nvcc -rdc=true put_get_signal.cu -lnvshmem -lcuda -o put_get_signal
nvshmrun -np 2 ./put_get_signal
```

预期输出：

```text
PE 1 dest = 10 20 30 40, sum = 100
PE 0 pulled sum = 100
```

两行的打印顺序可以互换，因为两个 PE 各自打印。

本地复算可以在没有 GPU 的机器上执行：

```bash
python3 nvshmem_put_get_quiet_signal_trace.py
```

## 八、常见错误与现象

| 写法 | 现象 |
|---|---|
| PE 1 在 `ready` 变成 1 之前读取 `dest` | 可能读到初始化值 0，和变成 0 或其它旧值 |
| PE 0 在 `quiet` 返回前改写 `source` | PE 1 可能收到被改写后的数，和不再是 100 |
| signal 发在 `quiet` 之前，且没有使用 `put_signal` | PE 1 可能先看到 `ready==1`，此时 `dest` 尚未全部到达 |
| PE 0 在 `done` 变成 1 之前 `get` | 可能拉回 `result` 的初始值 0 |
| 把 `ready` 更新到 PE 0 自己的对称对象上 | PE 1 等待的是 PE 1 本地的 `ready`，会一直等不到 1 |
| 用 1 个 PE 启动这个程序 | 程序打印 `need exactly 2 PEs` 并退出 |

## 自测

1. **`put` 返回后，PE 1 能否立刻读取 `dest`？**
答：普通 `put` 返回时，数据已经离开本地 `source`。到达对端要等完成。这个例子用 `quiet` 确认送达，再用 `signal` 通知 PE 1。

2. **`quiet` 返回后，PE 1 是否已经知道可以读取？**
答：还不知道。`quiet` 只让 PE 0 确认自己发出的传输已经完成。PE 1 要等到 `ready == 1`。

3. **`10 + 20 + 30 + 40` 的中间和是多少？**
答：依次为 10、30、60、100。

4. **PE 0 在什么条件下执行 `get`？**
答：本地 `done` 等于 1 之后。这时 PE 1 已经把 100 写入 `result[0]`。

5. **`put_signal` 看到 signal 时保证什么？**
答：与这次 signal 配对的 put 数据已经到达对端。
