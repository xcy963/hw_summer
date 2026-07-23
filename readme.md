# QmmCustom 开发与验证记录

## 目标

实现 QmmCustom INT8 量化矩阵乘算子：

- 无 `pertoken_scale`：`INT8 x INT8 -> INT32`，要求逐元素精确一致。
- 有 `pertoken_scale`：先完成 INT32 矩阵乘，再按列乘 `scale`、按行乘
  `pertoken_scale`，输出 BF16。
- `x1` 使用 ND，`x2` 的物理数据使用 FRACTAL_NZ；Host 原型按题目要求仍将
  `x2` 声明为 ND。
- 云端目标为 `ascend910b`，本地验证设备为 `ascend910_93`。

## 分支与提交

| 分支 | 提交 | 用途 | CMake 配置 |
| --- | --- | --- | --- |
| `cloud-ascend910b` | `5de7405` | CANNJudge/云端提交 | 保持题目原始 `ascend910b` 配置不变 |
| `local-ascend910-93` | `ee9b93c` | 本机编译、安装和运行验证 | 仅本地改为 `ascend910_93` 和 RUN 包 |

云端分支只修改 Host、Kernel 和 tiling-key 三个共享源码文件，没有修改
`code/CMakeLists.txt`。

## 已完成修改

### 1. 修复 Matmul KFC 等待不退出

原实现经模板工程编译后，Matmul 被解析为 KFC `MatmulClient`，但 Kernel 只在
AIC 侧调用 Matmul，没有产生匹配的 AIV client 请求，导致 AIC KFC server
持续等待，运行时表现为 AICore 占用 100% 且算子不返回。

Kernel 现在只在非 Vector 编译侧定义 `ASCENDC_CUBE_ONLY`，使 AIC 使用纯 Cube
Matmul，同时保留 AIV 反量化代码：

```cpp
#if !defined(SPLIT_CORE_VEC)
#define ASCENDC_CUBE_ONLY
#endif
#include "lib/matmul_intf.h"
```

### 2. 显式注册 Cube/Vector 混合核

- 在 `tiling_key_qmm_custom.h` 中选择 `ASCENDC_TPL_MIX_AIC_1_2`。
- Host tiling 通过 `ASCENDC_TPL_SEL_PARAM` 选择 INT8 模板实例。
- Kernel 入口改为与模板声明匹配的模板函数。
- 编译产物已经确认同时包含 AIC/AIV kernel，`taskRation` 为 `1:2`。

### 3. 完成 Cube/Vector 同步和资源释放

- Cube 将 INT32 中间结果写入 workspace 后设置跨核 flag。
- 两个配对 Vector 核等待 flag，再分别处理该 Cube 核负责的行。
- Vector 以 4096 列为 tile，完成 INT32 到 FP32、双 scale 相乘和 BF16 转换。
- Kernel 结束前调用 `TPipe::Destroy()`，释放 Matmul/队列相关资源。

### 4. 保留并验证多核与 FRACTAL_NZ 访问

- 小 M 主要沿 N 维切分，大 M 使用 M/N 二维切分。
- 根据 `TCubeTiling::iterateOrder` 计算每个核的 M/N block。
- FRACTAL_NZ 权重按 `nStart * K` 定位 32 列对齐块。
- M/N 尾块使用实际行列数，覆盖 `M=1`、`M=50` 等非对齐场景。

## 本地验证进度

在 `ascend910_93`、CANN 9.0.0 环境完成 clean build、RUN 包安装和 ACLNN
调用验证。测试覆盖下列 12 个 shape，每个 shape 同时执行 INT32 和 BF16
模式，共 24 条：

```text
(1, 4096, 4096)       (1, 4096, 6144)
(1, 4096, 24576)      (1, 12288, 4096)
(50, 4096, 4096)      (50, 4096, 6144)
(50, 4096, 24576)     (50, 12288, 4096)
(4096, 4096, 4096)    (4096, 4096, 6144)
(4096, 4096, 24576)   (4096, 12288, 4096)
```

当前本地结果：

| 模式 | 通过数 | mismatch |
| --- | ---: | ---: |
| INT32 | 12/12 | 0 |
| BF16 | 12/12 | 0 |
| 合计 | 24/24 | 0 |

本地测试不是简单的全 1 冒烟测试：A 使用全 1，B 的每个 FRACTAL_NZ 32 列
物理块使用不同的正负常数，per-channel scale 按列块变化，per-token scale
按行变化。因此该测试可以检查 NZ 块偏移、M/N 分核、两种 `iterateOrder`、
尾块和 Vector 反量化。最大 BF16 workspace 用例为
`M=4096,K=4096,N=24576`，同样通过且 mismatch 为 0。

清理临时调试日志后已重新构建最终本地安装包，并分别复测 INT32/BF16 代表
用例。云端 `ascend910b` 分支也已通过 CANN 9.0.0 工具链离线编译。

## 当前边界与下一步

- 本地 24/24 是结构化 FRACTAL_NZ 数据验证，不能替代 CANNJudge 的随机数据、
  精度阈值和性能统计。
- `cloud-ascend910b` 已具备提交条件，下一步等待云端 24 条正式结果；如有失败，
  需要结合失败 shape、模式、误差或运行日志继续定位。
- 课程仓库还需要提交可完整运行且保留输出的 notebook、直调 `.asc` 和团队报告，
  并按课程要求从个人 GitCode Fork 向 `cann/cann-launch-camp:master` 发起 PR。
