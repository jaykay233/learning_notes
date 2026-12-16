# AscendC · CPU 孪生开发环境与自定义算子工程

> 目标：在 **无 NPU** 的机器上用 CANN Toolkit 做 AscendC **CPU 域调测**（孪生调试），并按 Host/Kernel 握手读懂一份自定义算子工程。
>
> 官方说明：[CPU 域孪生调试](https://asc.gitcode.com/guide/programming_guide/debug_and_tuning/functional_debug/cpu_twin_debug.html)

读一份 CANN 自定义算子工程时，先看 [01 · 读懂一份 AscendC 自定义算子工程](01-mse-loss-custom-op-reading.md)。它按 MseLoss 讲 `op_host`、`op_kernel`、tiling、workspace 和双缓冲 `ProcessElementwise`。CPU 复算脚本是 [`code/mse_loss_trace.py`](code/mse_loss_trace.py)。

本目录已在 **macOS arm64 + Colima + Docker** 上跑通：`add_custom` CPU 孪生 `max_abs_diff=0.0`（CANN **9.2.0-beta.1** aarch64 + 910b-ops）。

---

## 0. 先看清本机约束

| 项目 | 状态 |
|---|---|
| 官方 CANN Toolkit | **仅 Linux**（x86_64 / aarch64），**不能**在 macOS 原生安装 |
| NPU 驱动 | CPU 孪生 **不需要** |
| 本目录能做什么 | 工程骨架、安装脚本、Docker；**真编译在 Linux/容器内** |

推荐路径（三选一）：

1. **远程 / 云上 Ubuntu** → `scripts/setup_linux_cpu.sh`
2. **本机 Colima（headless Docker，推荐）** → 见下节
3. **Linux 虚拟机**（UTM / Parallels / VirtualBox）

### macOS：Colima

```bash
export PATH="$HOME/.local/bin:$PATH"   # 或 brew install colima docker
colima start --cpu 4 --memory 8 --vm-type=vz   # Apple Silicon
docker context use colima
docker info   # OS 应为 Linux
```

Toolkit `.run` 装在 **容器内的 Linux**，不是 macOS 原生。

---

## 1. CPU 孪生是什么

```text
NPU 模式:  Kernel 编成 Device 代码 → 上板执行
CPU 模式:  Kernel 当 Host 程序链 CPU 调测库 → 本机跑通 + gdb/printf
```

CANN 8.x/9.x 工程侧用官方 `ascendc_library`，配置：

```bash
cmake -B build -DRUN_MODE=cpu -DSOC_VERSION=Ascend910B1
```

| `SOC_VERSION`（示例） | 常见对应 |
|---|---|
| `Ascend910B1` / `Ascend910B2` … | Atlas A2 / 800I A2（样例默认） |
| 以 `npu-smi info` 的 Name 加 `Ascend` 前缀为准 | 上板时必须匹配 |

旧文档里的 `CMAKE_ASC_ARCHITECTURES=dav-2201` 对应 910B 一代；本示例 `run.sh` 用 `-v Ascend910B1`。

AI Core 内部的 AIC、AIV、片上存储和搬运通路见 [20 · AI Core 内部](../ascend-ai-compiler/20-aicore-internals.md)。910B1 有 24 个 AI Core，对应 24 个 AIC 和 48 个 AIV。

---

## 2. Linux 上装环境（CPU 调测最小集）

### 2.1 系统依赖

- OS：Ubuntu 20.04/22.04 等官方支持发行版
- gcc/g++ ≥ 7.3、cmake ≥ 3.16、Python 3.7–3.11 + pip

### 2.2 安装 CANN Toolkit + ops（无需驱动）

1. 从 [昇腾社区 CANN 下载](https://www.hiascend.com/software/cann) 或 OBS 获取匹配架构包。aarch64 示例（9.2.0-beta.1）：

```bash
# Toolkit ~1.4GB
wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.T1/Ascend-cann-toolkit_9.2.0-beta.1_linux-aarch64.run
# 910B ops（与 dav-2201 / Ascend910B* 配套）~2.3GB
wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.T1/Ascend-cann-910b-ops_9.2.0-beta.1_linux-aarch64.run

chmod +x Ascend-cann-*.run
./Ascend-cann-toolkit_9.2.0-beta.1_linux-aarch64.run --quiet --install --install-path=/usr/local/Ascend --install-for-all
./Ascend-cann-910b-ops_9.2.0-beta.1_linux-aarch64.run --quiet --install --install-path=/usr/local/Ascend --install-for-all
```

2. 环境变量（CANN **9.x** 路径；每次开终端或写入 `~/.bashrc`）：

```bash
# 9.x root 默认：
source /usr/local/Ascend/cann/set_env.sh
# 若脚本在 set -u 下报 unbound variable，可先：set +u; source ...; set -u

# 旧版 toolkit 布局仍可能是：
# source $HOME/Ascend/ascend-toolkit/latest/set_env.sh
```

`set_env` 后应有非空的 `ASCEND_HOME_PATH`（9.2 常见为 `/usr/local/Ascend/cann-9.2.0-beta.1`）。

依赖检查：

```bash
bash scripts/setup_linux_cpu.sh
```

---

## 3. 编译运行示例（`examples/add_custom`）

在 **已 source set_env.sh 的 Linux / 容器** 上：

```bash
cd examples/add_custom
bash run.sh -r cpu -v Ascend910B1
```

等价手动：

```bash
cmake -B build -DRUN_MODE=cpu -DSOC_VERSION=Ascend910B1 -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
# run.sh 会设置 cpudebug / tikicpulib / simulator 的 LD_LIBRARY_PATH
./build/add_custom_cpu
```

期望：8 核 CPU twin `SUCCESS`，`verify_result.py` 报 `max_abs_diff=0.0`。

调试：

```bash
gdb --args ./build/add_custom_cpu
(gdb) set follow-fork-mode child   # CPU 调测常多进程
```

---

## 4. Docker（本机 macOS + Colima，按需启停）

**推荐：不要长期挂着容器。** Toolkit 已打进镜像 `ascendc-cpu-dev:cann92`（~15GB，本机已 commit）；每次用完 `--rm` 退出，`docker ps` 为空。Colima 也可一起关掉省电。

```bash
cd ascendc
# 一键跑示例（临时起容器 → 编跑 → 自动删容器）
bash scripts/with_docker.sh make

# 交互调试完 exit 即销毁容器
bash scripts/with_docker.sh

# 任意命令
bash scripts/with_docker.sh -- 'cd examples/add_custom && bash run.sh -r cpu -v Ascend910B1'

# 跑完连 Colima VM 也停掉（下次脚本会自动 colima start）
bash scripts/with_docker.sh --stop-colima -- make
```

手动等价写法：

```bash
colima start --vm-type=vz   # 若未起
docker run --rm -it \
  -v "$PWD":/workspace -w /workspace \
  ascendc-cpu-dev:cann92 bash
# exit 后容器消失；不用 Docker 时：colima stop
```

首次从零构建（无 `cann92` 时）：

```bash
docker build -t ascendc-cpu-dev -f docker/Dockerfile .
# 装 Toolkit/ops 进一次性容器后：
# docker commit <id> ascendc-cpu-dev:cann92
```

离线包：`docker/cann-packages/`（`*.run` 已 gitignore）。Docker Hub 不通时给 Colima 内 `dockerd` 配 HTTP(S)_PROXY。

---

## 5. 目录结构

```text
ascendc/
├── README.md
├── 01-mse-loss-custom-op-reading.md   # 自定义算子工程阅读：Host/Kernel、tiling、workspace、双缓冲
├── code/mse_loss_trace.py             # CPU 复算 golden 与 tiling
├── .gitignore                # build / cceprint / *.run 等
├── scripts/setup_linux_cpu.sh
├── scripts/with_docker.sh    # 按需启停：--rm 一键跑 / 交互
├── docker/
│   ├── Dockerfile
│   └── cann-packages/        # 放官方 .run（不入库）
└── examples/add_custom/      # vector add + run.sh
```

---

## 6. 常见坑

| 现象 | 处理 |
|---|---|
| macOS 上 `cmake` 找不到 AscendC | 正常；进 Colima 容器 |
| `ASCEND_HOME_PATH` 空 | `source /usr/local/Ascend/cann/set_env.sh`（9.x） |
| 链接缺 `aclrt*` | CPU 模式需 `tools/cpudebug` 的 `ascendc_acl_stub` 等；用本目录 `CMakeLists.txt` / `run.sh` |
| 运行缺 `libpem_davinci.so` | `LD_LIBRARY_PATH` 加上 `aarch64-linux/simulator/dav_2201/lib`（`run.sh` 已带） |
| 仅 BuiltIn 关键字区分的重载冲突 | CPU 模式关键字被置空，勿靠 `__aicore__` 区分同名函数 |
| 与 NPU 结果不一致 | CPU 孪生偏功能；性能/部分精度以 NPU 为准 |

---

## 7. 已经覆盖

- [x] CPU 孪生环境与 `add_custom`
- [x] 自定义算子工程阅读：目录分工、Host/Kernel 握手、tiling、workspace、双缓冲 `ProcessElementwise`（[01](01-mse-loss-custom-op-reading.md)）

下一份工程课读 `ProcessReduce`：核内累加、单核写回，以及多核 64B 槽。

本地 PDF 参考：`~/Downloads/books/CANN ... Ascend C算子开发指南.pdf`。
