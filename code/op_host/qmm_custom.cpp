/*
 * Host 代码运行在 CPU：它不做矩阵乘法，而是注册算子接口、推导输出 shape、
 * 生成 tiling（分块）计划，并申请 workspace。Kernel 才运行在 NPU 上计算。
 */
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

#include <algorithm>

#include "../op_kernel/qmm_custom_tiling.h"
#include "../op_kernel/tiling_key_qmm_custom.h"

// MultiCoreMatmulTiling、CubeFormat 等 Matmul tiling 类型位于此命名空间。
using namespace matmul_tiling;

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 从运行时上下文拿到输入。前三个必选，pertoken_scale 是可选输入。
    const gert::Tensor *x1 = context->GetRequiredInputTensor(0);
    const gert::Tensor *x2 = context->GetRequiredInputTensor(1);
    const gert::Tensor *scale = context->GetRequiredInputTensor(2);
    const gert::Tensor *perToken = context->GetOptionalInputTensor(3);
    if (x1 == nullptr || x2 == nullptr || scale == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // x1 是普通 ND，所以 storage shape 就是逻辑 shape [M, K]。
    const gert::Shape x1Shape = x1->GetStorageShape();
    if (x1Shape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t m64 = x1Shape.GetDim(0);
    const int64_t k64 = x1Shape.GetDim(1);
    // x2 物理上是 FRACTAL_NZ，storage shape 往往是分块后的 4 维，不能按
    // 逻辑 [K,N] 读取；scale 是普通 ND[N]，因此从它获得逻辑 N。
    const int64_t n64 = static_cast<int64_t>(scale->GetShapeSize());
    if (m64 <= 0 || k64 <= 0 || n64 <= 0 ||
        m64 > UINT32_MAX || k64 > UINT32_MAX || n64 > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t coreLimit = platform.GetCoreNumAic();
    if (coreLimit == 0) {
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    // 创建 CANN 提供的 Matmul 分块生成器。
    const auto ceilDiv = [](uint32_t value, uint32_t divisor) -> uint32_t {
        return (value + divisor - 1U) / divisor;
    };
    const auto alignUp = [&](uint32_t value, uint32_t alignment) -> uint32_t {
        return ceilDiv(value, alignment) * alignment;
    };
    uint32_t mDim = 1;
    uint32_t nDim = 1;
    if (m64 <= 64) {
        nDim = std::min(coreLimit, ceilDiv(static_cast<uint32_t>(n64), 256U));
    } else if (perToken != nullptr && m64 == 4096 && k64 == 4096 && n64 == 4096) {
        // 该 BF16 shape 的 Vector 后处理仍是主瓶颈。10x2 让每个 AIV 的
        // 行循环减半，同时保持 20 个 AIC 和 40 个 AIV 全部工作。
        mDim = std::min(10U, coreLimit);
        nDim = std::min(2U, coreLimit / mDim);
    } else {
        // 其余大 M shape 使用 5x4；N=6144 和 K=12288 下继续增加 M 切分
        // 会显著降低 Cube 效率，无法抵消 Vector 侧收益。
        mDim = std::min(5U, coreLimit);
        nDim = std::min(4U, coreLimit / mDim);
    }
    const uint32_t singleM = alignUp(
        ceilDiv(static_cast<uint32_t>(m64), mDim), 16U);
    const uint32_t singleN = alignUp(
        ceilDiv(static_cast<uint32_t>(n64), nDim), 32U);

    MultiCoreMatmulTiling cubeTiling(platform);
    cubeTiling.SetDim(static_cast<int32_t>(mDim * nDim));
    cubeTiling.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8);
    // B 在 GM 中就是 FRACTAL_NZ；该描述必须与 Kernel 的 MatmulType 一致，
    // 否则 tiling 会按 ND 计算物理偏移，导致大 N / 非对齐分块读错权重。
    cubeTiling.SetBType(TPosition::GM, CubeFormat::NZ, DataType::DT_INT8);
    cubeTiling.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_INT32);
    cubeTiling.SetShape(static_cast<uint32_t>(m64), static_cast<uint32_t>(n64),
                        static_cast<uint32_t>(k64));
    cubeTiling.SetOrgShape(static_cast<uint32_t>(m64), static_cast<uint32_t>(n64),
                           static_cast<uint32_t>(k64));
    cubeTiling.SetSingleShape(static_cast<int32_t>(singleM),
                               static_cast<int32_t>(singleN),
                               static_cast<int32_t>(k64));
    cubeTiling.SetAlignSplit(16, 32, -1);
    cubeTiling.SetBias(false);

    // 取得运行时分配的 tiling 内存，把 Matmul 库生成的计划写进去。
    QmmCustomTilingData *tiling = context->GetTilingData<QmmCustomTilingData>();
    if (tiling == nullptr || cubeTiling.GetTiling(tiling->cubeTilingData) == -1) {
        return ge::GRAPH_FAILED;
    }
    tiling->m = static_cast<uint32_t>(m64);
    tiling->n = static_cast<uint32_t>(n64);
    tiling->k = static_cast<uint32_t>(k64);
    tiling->hasPerTokenScale = perToken == nullptr ? 0U : 1U;
    tiling->coreNum = tiling->cubeTilingData.usedCoreNum;
    tiling->ubSize = ubSize;
    // 显式设置启动核数；遗漏该设置时运行时不会保证 kernel 与 tiling 一致。
    context->SetBlockDim(tiling->coreNum);
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(ge::DT_INT8));

    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const size_t systemWorkspace = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
    // BF16 路径先把 INT32 中间矩阵 C 写入 workspace，再由 Vector 读取它并
    // 乘两个 scale；INT32 路径直接写 y，所以不需要这块额外空间。
    const size_t intermediate = perToken == nullptr ? 0 :
        static_cast<size_t>(m64) * static_cast<size_t>(n64) * sizeof(int32_t);
    workspace[0] = intermediate + systemWorkspace;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    // y 的逻辑 shape 是 [M,N]：M 来自 x1，N 来自 scale 的长度。
    const gert::Shape *x1 = context->GetInputShape(0);
    const gert::Shape *scale = context->GetInputShape(2);
    if (x1 == nullptr || scale == nullptr || x1->GetDimNum() != 2 || scale->GetDimNum() != 1) {
        return GRAPH_FAILED;
    }
    gert::Shape *y = context->GetOutputShape(0);
    y->SetDimNum(2);
    y->SetDim(0, x1->GetDim(0));
    y->SetDim(1, scale->GetDim(0));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const ge::DataType perTokenType = context->GetOptionalInputDataType(3);
    const ge::DataType outputType = perTokenType == ge::DT_UNDEFINED ?
        ge::DT_INT32 : ge::DT_BF16;
    return context->SetOutputDataType(0, outputType);
}
}  // namespace ge

namespace ops {
class QmmCustom : public OpDef {
public:
    explicit QmmCustom(const char *name) : OpDef(name)
    {
        // Opbuild 按列表下标配对数据类型。y 有 BF16/INT32 两个分支，因此所有
        // 公共输入也要重复两次，分别对应两个输出分支。
        this->Input("x1").ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        // 题目要求：虽然 x2 的实际内存是 FRACTAL_NZ，OpDef 原型仍声明 ND。
        this->Input("x2").ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("scale").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("pertoken_scale").ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(QmmCustom);
}  // namespace ops
