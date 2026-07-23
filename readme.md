# QmmCustom：从本地编译到 24 条正确性测试

这份文档面向第一次接触 CANN/Ascend C 算子开发的同学。目标不是只给出一串
命令，而是说明每一步做了什么、测试程序怎样调用算子，以及应该按什么顺序读
Host 和 Kernel 代码。

## 1. 算子做什么

QmmCustom 接收两个 INT8 矩阵：

- `x1`：逻辑 shape 为 `[M,K]`，ND 格式。
- `x2`：逻辑 shape 为 `[K,N]`，物理数据按 FRACTAL_NZ 排布。
- `scale`：shape 为 `[N]`，每个输出通道一个缩放值。
- `pertoken_scale`：可选输入，shape 为 `[M]`，每个 token/行一个缩放值。

是否传入 `pertoken_scale` 决定了两种测试模式：

```text
INT32 模式：y = x1 @ x2
BF16 模式：y[m,n] = BF16((x1 @ x2)[m,n] * scale[n] * pertoken_scale[m])
```

INT32 模式只需要 Cube 矩阵乘；BF16 模式先由 Cube 生成 INT32 中间结果，再由
Vector 完成反量化和 BF16 转换。

## 2. 仓库结构和两个分支

```text
QmmCustom_problem_252_template/
├── code/
│   ├── CMakeLists.txt                  # 目标芯片和算子包类型
│   ├── op_host/
│   │   └── qmm_custom.cpp              # CPU Host：算子注册、推导、tiling
│   └── op_kernel/
│       ├── qmm_custom.cpp              # NPU Kernel：Cube + Vector 计算
│       ├── qmm_custom_tiling.h          # Host 传给 Kernel 的分块结构
│       └── tiling_key_qmm_custom.h      # 1 AIC : 2 AIV 混合模板
├── tests/
│   ├── qmm_smoke.cpp                   # ACLNN 正确性测试程序
│   ├── run_local.sh                    # 编译、安装、测试的一键入口
│   └── run_24_cases.sh                 # 云端顺序一致的 24 条用例
├── 要求.md                              # 题目原始要求
└── readme.md                            # 本文档
```

仓库使用两个分支隔离本地和云端芯片配置：

| 分支 | 用途 | `ASCEND_COMPUTE_UNIT` | 包类型 |
| --- | --- | --- | --- |
| `local-ascend910-93` | 本机编译、安装、运行 | `ascend910_93` | `RUN` |
| `cloud-ascend910b` | CANNJudge 提交 | `ascend910b` | `SHARED` |

Host/Kernel 的算法修改应该同步到两个分支；`code/CMakeLists.txt` 和 Host 末尾的
芯片 `AddConfig` 保持各分支自己的配置。不要在本地 910_93 上直接运行
`cloud-ascend910b` 的二进制。

## 3. 本地环境要求

本项目已经验证过的环境是：

- Linux aarch64。
- CANN 9.0.0。
- 本地 NPU 型号 `ascend910_93`。
- CMake 3.16 或更高、GCC/G++ 9。
- 至少约 1 GiB 可用 NPU 显存，用于最大 BF16 测例及 workspace。

先确认驱动和 NPU 正常：

```bash
npu-smi info
```

再加载 CANN 环境。路径按实际安装位置修改：

```bash
source /home/developer/Ascend/ascend-toolkit/set_env.sh
echo "$ASCEND_HOME_PATH"
```

`ASCEND_HOME_PATH` 应输出 CANN 安装目录。如果为空，后续 CMake 找不到 ASC
工具链，测试程序也找不到 ACL/ACLNN 头文件和动态库。

最后切到本地测试分支：

```bash
cd /mnt/workspace/gitCode/temp/QmmCustom_problem_252_template
git switch local-ascend910-93
```

## 4. 最快跑通：一条命令

先给脚本执行权限（仓库已保存权限，通常不需要重复执行）：

```bash
chmod +x tests/run_local.sh tests/run_24_cases.sh
```

运行两个代表用例，一个 INT32、一个 BF16：

```bash
./tests/run_local.sh smoke
```

脚本会依次执行五步：

1. 用 CMake 配置 `code/`。
2. 编译 Host、Kernel 和 ACLNN 接口，生成 `.run` 算子包。
3. 把算子安装到隔离目录 `/tmp/qmm-custom-local/opp`。
4. 编译仓库内的 `tests/qmm_smoke.cpp`。
5. 通过 ACLNN 调用算子，并在 CPU 上逐元素检查结果。

成功时末尾应看到：

```text
mismatches=0/204800
M=50 K=4096 N=4096 mode=int32 ...: PASS
mismatches=0/204800
M=50 K=4096 N=4096 mode=bf16 ...: PASS
```

`mismatches=0` 比只看到程序正常退出更重要：它表示 NPU 输出的每个元素都与
CPU 期望值一致。

## 5. 跑完整 24 条测试

```bash
./tests/run_local.sh all
```

12 个 shape 每个依次运行 INT32 和 BF16，因此共有 24 条。脚本使用 `set -e`，
任意一条失败会立即停止；全部通过时输出：

```text
All 24 QmmCustom cases passed.
```

测试顺序与云端成绩页面一致：

| 云端序号 | M/K/N | 模式 | Host tiling 分支 |
| --- | --- | --- | --- |
| 1 / 2 | `1/4096/4096` | INT32 / BF16 | 小 M，只切 N |
| 3 / 4 | `1/4096/6144` | INT32 / BF16 | 小 M，只切 N |
| 5 / 6 | `1/4096/24576` | INT32 / BF16 | 小 M，只切 N |
| 7 / 8 | `1/12288/4096` | INT32 / BF16 | 小 M，只切 N |
| 9 / 10 | `50/4096/4096` | INT32 / BF16 | 小 M，只切 N |
| 11 / 12 | `50/4096/6144` | INT32 / BF16 | 小 M，只切 N |
| 13 / 14 | `50/4096/24576` | INT32 / BF16 | 小 M，只切 N |
| 15 / 16 | `50/12288/4096` | INT32 / BF16 | 小 M，只切 N |
| 17 / 18 | `4096/4096/4096` | INT32 / BF16 | INT32 `5x4`；BF16 专用 `10x2` |
| 19 / 20 | `4096/4096/6144` | INT32 / BF16 | 通用大 M，`5x4` |
| 21 / 22 | `4096/4096/24576` | INT32 / BF16 | 通用大 M，`5x4` |
| 23 / 24 | `4096/12288/4096` | INT32 / BF16 | 通用大 M，`5x4` |

其他重要运行时分支：

- 奇数序号的 INT32 测例不运行 Vector 反量化，Cube 直接写输出 `y`。
- 偶数序号的 BF16 测例把 Cube 结果写入 workspace，再由 Vector 写 `y`。
- 第 18/20/22/24 条 `M=4096` BF16 测例会把 per-token scale 缓存在 UB。
- 第 2/4/6/8/10/12/14/16 条小 M BF16 测例直接从 GM 读取 token scale。
- `M=1`、`M=50` 会覆盖非对齐尾块，验证 `GetCoreRange` 的裁剪逻辑。

## 6. 只跑一个用例

调试时不需要每次等待 24 条全部完成。例如只跑第 18 条：

```bash
./tests/run_local.sh single 4096 4096 4096 bf16
```

参数顺序是：

```text
single M K N int32|bf16
```

测试 runner 默认使用 device 0。使用其他设备时设置：

```bash
QMM_DEVICE_ID=1 ./tests/run_local.sh single 50 4096 4096 int32
```

编译产物默认放在 `/tmp/qmm-custom-local`。需要保留多套实验版本时可以指定：

```bash
QMM_WORK_DIR=/tmp/qmm-experiment-a ./tests/run_local.sh smoke
```

## 7. 一键脚本背后的手动流程

理解下面的过程有助于排查“编译成功但运行找不到算子”的问题。

### 7.1 配置和编译算子

```bash
cmake -S code -B /tmp/qmm-custom-local/build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/qmm-custom-local/build --target binary --parallel 8
cmake --build /tmp/qmm-custom-local/build --target package --parallel 8
```

`binary` 目标生成 Host tiling 和 NPU kernel；`package` 目标生成
`custom_opp_ubuntu_aarch64.run`。先构建 `binary`，否则某些 CANN 版本会在打包时
报告找不到 kernel `binary/config`。

### 7.2 安装到隔离 OPP 目录

```bash
/tmp/qmm-custom-local/build/custom_opp_ubuntu_aarch64.run \
  --quiet --install-path=/tmp/qmm-custom-local/opp
source /tmp/qmm-custom-local/opp/vendors/custom/bin/set_env.bash
```

这里不安装到系统目录，而是安装到 `/tmp`。`set_env.bash` 会设置：

- `ASCEND_CUSTOM_OPP_PATH`：运行时到哪里找自定义算子注册和 kernel。
- `LD_LIBRARY_PATH`：运行时到哪里找 `libcust_opapi.so`。

每次打开新终端，如果要直接运行已编译 runner，都要重新 `source` 这个文件。

### 7.3 ACLNN 测试程序怎样调用算子

核心调用位于 `tests/qmm_smoke.cpp`：

```cpp
aclnnQmmCustomGetWorkspaceSize(..., &workspaceSize, &executor);
aclnnQmmCustom(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);
```

第一步触发 Host 的 shape/dtype 推导和 `TilingFunc`，第二步下发 NPU kernel，
同步 stream 后 CPU 才能安全读取并检查输出。

## 8. 测试数据为什么能发现错误

本地 runner 不是只检查“算子有没有崩溃”：

- `x1` 全为 1，CPU 期望值容易计算。
- `x2` 每个 FRACTAL_NZ 32 列块使用不同的正负常数，可发现 NZ 物理偏移错误。
- `scale[n]` 按 32 列块交替使用 `0.5` 和 `-0.25`，可发现列 scale 错位。
- `pertoken_scale[m]` 按行交替使用 `0.5` 和 `-0.25`，可发现行切分错误。
- INT32 要求逐元素完全相等；当前结构化 BF16 数据也使用精确编码比较。

这套测试覆盖分核、NZ 偏移、尾块、Cube/Vector 同步和两种输出模式，但它仍然
不是随机数据测试，不能代替云端 CANNJudge 的最终精度与性能结果。

## 9. 小白应该从哪个函数开始读

不要从文件第一行顺序读到最后。推荐阅读路径如下：

```text
ops::QmmCustom（看接口）
        |
        v
InferShape / InferDataType（看输出怎么决定）
        |
        v
TilingFunc（看三类 shape 如何分核、如何申请 workspace）
        |
        v
qmm_custom kernel 入口（看 NPU 执行总流程）
        |
        +--> Init（看两种模式的 GM 地址指向哪里）
        |
        +--> RunMatmul（看 Cube 如何计算当前核子矩阵）
        |
        +--> GetCoreRange（看 coreIdx 如何映射到 M/N 区间）
        |
        +--> Dequantize（看 BF16 Vector 流水和双缓冲）
```

具体建议：

1. 先看 `ops::QmmCustom`，确认四个输入、一个输出以及可选输入的含义。
2. 看 `InferDataType`，理解“有没有 pertoken_scale”为什么等价于 INT32/BF16。
3. 仔细看 `TilingFunc` 的三个 shape 分支，并对照第 5 节测试表。
4. 跳到 Kernel 文件末尾的 `qmm_custom`，这是所有 NPU 核的真实入口。
5. 看 `Init` 中 `c` 指向 workspace 还是 `y`，这是两种模式最关键的差别。
6. 看 `RunMatmul` 和 `GetCoreRange`，理解每个 AIC 只负责一个 `[rows,cols]` 块。
7. 最后看 `Dequantize`。先理解同步和行列范围，再看 UB 队列及 Vector 指令。
8. 阅读 `tests/qmm_smoke.cpp`，把 CPU 调用、Host tiling、NPU kernel 串起来。

## 10. 本地性能 profiling

先至少运行一次本地脚本，确保算子包和 runner 已生成：

```bash
./tests/run_local.sh smoke
source /tmp/qmm-custom-local/opp/vendors/custom/bin/set_env.bash
```

然后对单个用例采集 `msprof`：

```bash
msprof \
  --output=/tmp/qmm-profile-4096-bf16 \
  --task-time=l1 \
  --aic-metrics=PipeUtilization \
  /tmp/qmm-custom-local/qmm_smoke 4096 4096 4096 bf16
```

主要查看导出目录中的 `op_summary_*.csv`：

- `Task Duration`：整个 QmmCustom kernel 时间。
- `aicore_time`：Cube/AIC 时间。
- `aiv_time`：Vector/AIV 时间。
- `aic_mte2_time`、`aiv_mte2_time`：GM 搬入相关时间。
- `aiv_mte3_time`：Vector 写回 GM 相关时间。

本地 `ascend910_93` 与云端 `ascend910b` 的绝对耗时不能直接比较。本地数据适合
做同一台机器、同一 shape、修改前后的相对对照。

## 11. 云端分支验证与提交

完成本地正确性测试后，把共享源码改动同步到 `cloud-ascend910b`，再切换分支：

```bash
git switch cloud-ascend910b
```

云端目标可在本地做离线编译检查：

```bash
cmake -S code -B /tmp/qmm-cloud-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/qmm-cloud-build --target binary --parallel 8
cmake --build /tmp/qmm-cloud-build --parallel 8
```

这只能证明 `ascend910b` Host、Kernel、注册和 ACLNN 接口可以编译，不能在
本地 `ascend910_93` 上验证云端真实性能。最终仍需提交 `cloud-ascend910b`
分支到 CANNJudge。

## 12. 常见问题

### `This is not the local-ascend910-93 branch`

当前在云端分支。执行 `git switch local-ascend910-93` 后再运行本地测试。

### CMake 找不到 `ASC`

通常是没有加载 CANN 环境。重新执行：

```bash
source /home/developer/Ascend/ascend-toolkit/set_env.sh
```

### 运行时提示找不到 `libcust_opapi.so` 或找不到 QmmCustom

当前终端没有加载自定义 OPP 环境：

```bash
source /tmp/qmm-custom-local/opp/vendors/custom/bin/set_env.bash
```

### 打包时报找不到 `binary/config`

先构建 kernel binary，再打包：

```bash
cmake --build /tmp/qmm-custom-local/build --target binary --parallel 8
cmake --build /tmp/qmm-custom-local/build --target package --parallel 8
```

### `aclrtSetDevice(0)` 失败

先用 `npu-smi info` 检查设备和驱动。若可用设备不是 0，通过
`QMM_DEVICE_ID=<id>` 指定。

### 最大 BF16 用例显存不足

`4096/4096/24576 BF16` 的 INT32 中间 workspace 约 400 MiB，测试还需要输入、
输出和 CANN 系统 workspace。先停止其他占用 NPU 显存的进程，或先用
`smoke`/`single` 验证较小 shape。

## 13. 当前验证状态

- 本地 12 个 shape x INT32/BF16，共 24 条全部通过。
- 所有本地结构化测试均为 `0 mismatch`。
- 最大 `4096/4096/24576 BF16` 用例通过。
- `ascend910b` Host、Kernel、注册和 ACLNN 接口离线编译通过。
- 最近一次云端得分为 `75.02`；第一名参考分数为 `94.53`。
