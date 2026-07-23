/*
 * QmmCustom Host 侧入口，运行在 CPU 上。
 *
 * 初学者建议按下面的顺序阅读本文件：
 *   1. ops::QmmCustom：声明算子有哪几个输入和输出；
 *   2. ge::InferShape / InferDataType：决定输出 shape 和 dtype；
 *   3. optiling::TilingFunc：根据 M/K/N 和模式选择分核方案，并申请 workspace。
 *
 * Host 侧只制定“怎么计算”的计划，不执行矩阵乘法。真正的计算在
 * op_kernel/qmm_custom.cpp 中由 NPU 的 Cube 和 Vector 单元完成。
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
// ACLNN 执行算子前会调用本函数。context 中包含输入描述、目标芯片信息以及
// 用来回传 tiling/workspace 的内存。返回 GRAPH_FAILED 会使本次算子调用失败。
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入 0~2 必须存在。输入 3 是否存在同时决定计算模式：
    //   nullptr：INT8 x INT8 -> INT32，对应每个 shape 的 int32 测例；
    //   非 nullptr：矩阵乘后反量化为 BF16，对应每个 shape 的 bf16 测例。
    const gert::Tensor *x1 = context->GetRequiredInputTensor(0);
    const gert::Tensor *x2 = context->GetRequiredInputTensor(1);
    const gert::Tensor *scale = context->GetRequiredInputTensor(2);
    const gert::Tensor *perToken = context->GetOptionalInputTensor(3);
    if (x1 == nullptr || x2 == nullptr || scale == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // x1 是普通 ND，storage shape 就是逻辑 shape [M, K]，因此 M/K 从这里取。
    const gert::Shape x1Shape = x1->GetStorageShape();
    if (x1Shape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t m64 = x1Shape.GetDim(0);
    const int64_t k64 = x1Shape.GetDim(1);
    // x2 物理上是 FRACTAL_NZ，storage shape 往往是分块后的 4 维，不能按
    // 逻辑 [K,N] 读取；scale 始终是普通 ND[N]，所以 N 从 scale 的元素数取。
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

    // ceilDiv 用于“不能整除时多分一个块”，alignUp 用于满足 Cube 的对齐要求。
    const auto ceilDiv = [](uint32_t value, uint32_t divisor) -> uint32_t {
        return (value + divisor - 1U) / divisor;
    };
    const auto alignUp = [&](uint32_t value, uint32_t alignment) -> uint32_t {
        return ceilDiv(value, alignment) * alignment;
    };
    uint32_t mDim = 1;
    uint32_t nDim = 1;
    if (m64 <= 64) {
        // 小 M 分支：覆盖 M=1 和 M=50 的全部 8 个 shape，也就是 16 条
        // INT32/BF16 测例。M 很小时切 M 会产生大量空块，所以只沿 N 切分；
        // 每个 AIC 至少负责约 256 列，核数不超过芯片可用 AIC 数。
        nDim = std::min(coreLimit, ceilDiv(static_cast<uint32_t>(n64), 256U));
    } else if (perToken != nullptr && m64 == 4096 && k64 == 4096 && n64 == 4096) {
        // 大 M BF16 专用分支：只覆盖 (4096,4096,4096) BF16，即第 18 条
        // 测例。该 shape 的 Vector 反量化是主瓶颈，10x2 让每个 AIV 的行
        // 循环减半，同时保持 20 个 AIC 和 40 个 AIV 全部工作。
        mDim = std::min(10U, coreLimit);
        nDim = std::min(2U, coreLimit / mDim);
    } else {
        // 通用大 M 分支：覆盖剩余 7 条 M=4096 测例。使用 5x4 共 20 个
        // Cube 分块；N=6144 或 K=12288 时继续增加 M 切分会降低 Cube
        // 效率，无法抵消 Vector 侧的收益。
        mDim = std::min(5U, coreLimit);
        nDim = std::min(4U, coreLimit / mDim);
    }
    // INT8 Cube 的 M 基本对齐单位为 16，NZ 权重按 32 列组织，因此单核
    // M/N 范围分别向上对齐到 16/32。GetCoreRange 会在尾块恢复真实行列数。
    const uint32_t singleM = alignUp(
        ceilDiv(static_cast<uint32_t>(m64), mDim), 16U);
    const uint32_t singleN = alignUp(
        ceilDiv(static_cast<uint32_t>(n64), nDim), 32U);

    // 把上面的“分几块”交给 CANN Matmul tiling API，继续生成 baseM/baseN/
    // baseK、搬运和循环顺序等更底层参数。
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

    // 取得运行时分配的 tiling 内存，把 Matmul 库生成的计划写进去。Kernel
    // 启动后通过 GET_TILING_DATA_WITH_STRUCT 读取同一份结构。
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
    // 启动的 AIC 数必须与 Matmul 实际使用核数一致。混合模板为 1 AIC : 2 AIV，
    // 因而 20 个 AIC 会配对 40 个 AIV。
    context->SetBlockDim(tiling->coreNum);
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(ge::DT_INT8));

    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const size_t systemWorkspace = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
    // 两种模式的 workspace 分支：
    //   INT32 测例：Cube 直接写 y，只保留 CANN 系统 workspace；
    //   BF16 测例：额外申请 M*N*sizeof(int32_t)，Cube 先写中间结果 C，
    //              Vector 再读 C、乘两个 scale 并写 BF16 输出。
    const size_t intermediate = perToken == nullptr ? 0 :
        static_cast<size_t>(m64) * static_cast<size_t>(n64) * sizeof(int32_t);
    workspace[0] = intermediate + systemWorkspace;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    // 两种模式的输出 shape 都是 [M,N]：M 来自 x1，N 来自 scale。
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
    // 与 TilingFunc 的模式判断保持一致：没有 pertoken_scale 输出 INT32，
    // 提供 pertoken_scale 输出 BF16。测试 runner 的 int32|bf16 参数最终会
    // 通过是否传入该可选 tensor 进入这里。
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
        // 这是阅读 Host 代码的起点：先看清算子签名。Opbuild 按列表下标配对
        // dtype；y 有 BF16/INT32 两个分支，所以公共输入的 dtype 也写两遍。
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
        // 注册 shape/dtype 推导、tiling 回调以及云端目标芯片。若在本地
        // ascend910_93 分支运行，CMake 和 AddConfig 会改为对应本地型号。
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(QmmCustom);
}  // namespace ops
