/*
 * Host 代码运行在 CPU：它不做矩阵乘法，而是注册算子接口、推导输出 shape、
 * 生成 tiling（分块）计划，并申请 workspace。Kernel 才运行在 NPU 上计算。
 */
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

#include "../op_kernel/qmm_custom_tiling.h"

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
    // 当前版本使用单核作为正确性基线。多核时要精确计算 NZ 权重的物理偏移，
    // 这属于后续性能优化工作。
    const int32_t coreNum = 1;
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    // 创建 CANN 提供的 Matmul 分块生成器。
    MultiCoreMatmulTiling cubeTiling(platform);
    cubeTiling.SetDim(coreNum);
    cubeTiling.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8);
    // B 在 GM 中就是 FRACTAL_NZ；该描述必须与 Kernel 的 MatmulType 一致，
    // 否则 tiling 会按 ND 计算物理偏移，导致大 N / 非对齐分块读错权重。
    cubeTiling.SetBType(TPosition::GM, CubeFormat::NZ, DataType::DT_INT8);
    cubeTiling.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_INT32);
    cubeTiling.SetShape(static_cast<uint32_t>(m64), static_cast<uint32_t>(n64),
                        static_cast<uint32_t>(k64));
    cubeTiling.SetOrgShape(static_cast<uint32_t>(m64), static_cast<uint32_t>(n64),
                           static_cast<uint32_t>(k64));
    // Matmul tiling 对 INT8 的尾块要求 M 按 16、N 按 32 对齐。不能直接把
    // 固定块写成 32x256：M=1、M=50 等场景会使 GetTiling 失败，进而导致
    // aclnnQmmCustomGetWorkspaceSize 返回 561002。
    const auto alignUp = [](uint32_t value, uint32_t alignment) -> uint32_t {
        return ((value + alignment - 1U) / alignment) * alignment;
    };
    const uint32_t singleM = alignUp(static_cast<uint32_t>(m64), 16U);
    const uint32_t singleN = alignUp(static_cast<uint32_t>(n64), 32U);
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
    tiling->coreNum = static_cast<uint32_t>(coreNum);
    tiling->ubSize = ubSize;
    // 显式设置启动核数；遗漏该设置时运行时不会保证 kernel 与 tiling 一致。
    context->SetBlockDim(static_cast<uint32_t>(coreNum));

    size_t *workspace = context->GetWorkspaceSizes(1);
    const size_t systemWorkspace = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
    tiling->systemWorkspaceSize = static_cast<uint64_t>(systemWorkspace);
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
    // 输出类型由调用方传入的 y 决定：无 optional 输入时应为 INT32，有时为
    // BF16。不能从这里的 optional 声明类型判断它是否真实存在。
    (void)context;
    return GRAPH_SUCCESS;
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
