/*
 * 编译期模板选择，不是运行时 shape 分支。
 *
 * DT_X1 目前只生成 INT8 实例；MIX_AIC_1_2 表示一个 Cube(AIC) 配两个
 * Vector(AIV)。因此 Host 启动 20 个 AIC 时，BF16 模式会有 40 个 AIV
 * 参与反量化。INT32 模式仍启动混合 kernel，但 AIV 会在 Dequantize 中返回。
 */
#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(QmmCustom,
    ASCENDC_TPL_DATATYPE_DECL(DT_X1, C_DT_INT8),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_DATATYPE_SEL(DT_X1, C_DT_INT8),
    ),
);
