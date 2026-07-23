#pragma once

#include <cstdint>

/*
 * Host（CPU）先根据输入 shape 制定“施工计划”，Kernel（NPU）再按计划计算。
 * 这个结构体就是二者之间传递的 tiling（二进制分块参数）。本文件会同时被
 * Host 和 Kernel 编译，所以只能放普通数据字段；不能包含 Host 专用的
 * register/tilingdata_base.h，否则会和 Kernel 的 DT_FLOAT 等宏冲突。
 * TCubeTiling 是 CANN Matmul 高阶 API 的详细分块参数。
 */
struct QmmCustomTilingData {
    uint32_t m;                 // x1 的行数：token 数。
    uint32_t n;                 // x2 的列数：输出通道数。
    uint32_t k;                 // 归约维度：x1 的列数/x2 的行数。
    uint32_t hasPerTokenScale;  // 1：BF16 反量化路径；0：直接输出 INT32。
    uint32_t coreNum;           // Matmul tiling 实际使用的 AI Core 数量。
    uint64_t ubSize;            // 单核 UB（片上高速缓存）大小，供记录和调试。
    TCubeTiling cubeTilingData; // CANN Matmul 库生成的全部切分细节。
};
