/*
 * Kernel 运行在 NPU：Cube 单元负责 INT8 矩阵乘法，Vector 单元负责逐元素
 * 反量化。无 pertoken_scale 时直接输出 INT32；有该输入时计算：
 * BF16(C[m,n] * scale[n] * pertoken_scale[m])。
 * GM 是全局内存，UB 是每个 AI Core 私有的高速片上缓存。
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#include "qmm_custom_tiling.h"

// Matmul、MatmulType、CubeFormat 等高阶 API 名称在此命名空间中。
using namespace matmul;
using namespace AscendC;

__aicore__ inline uint32_t QmmCeilDiv(uint32_t a, uint32_t b)
{
    // 整数向上取整，例如 CeilDiv(33, 32) = 2。
    return (a + b - 1U) / b;
}

class QmmCustomKernel {
public:
    // A：GM 中 INT8 ND 激活；B：GM 中 INT8 NZ 权重；C：GM 中 INT32 结果。
    // 第四个模板参数是 bias 类型占位，本算子没有实际 bias 输入。
    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::NZ, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>> matmul;

    __aicore__ void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR perToken,
                          GM_ADDR y, GM_ADDR workspace, const QmmCustomTilingData &t)
    {
        // 保存 Host 给出的 tiling 计划，后续反量化还要用到 M/N 和分块信息。
        tiling = t;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x1), t.m * t.k);
        // B 的物理内存是 NZ；MatmulType 的 CubeFormat::NZ 与 tiling 会决定
        // 如何解释它，长度字段仍填写逻辑 K*N。
        b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x2), t.k * t.n);
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scale), t.n);
        tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(perToken), t.m);
        if (t.hasPerTokenScale != 0) {
            // workspace 的开头保留给 Matmul 库。此前中间 C 从 workspace[0]
            // 写入，会破坏 KFC 的内部控制数据，因而多数 per-token 用例失败。
            auto intermediate = reinterpret_cast<__gm__ int32_t *>(
                workspace + t.systemWorkspaceSize);
            c.SetGlobalBuffer(intermediate, t.m * t.n);
            outBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y), t.m * t.n);
        } else {
            c.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(y), t.m * t.n);
        }
    }

    __aicore__ void RunMatmul()
    {
        // 绑定输入并让 Cube 一次完成本核负责的所有 Matmul 分块。
        matmul.SetTensorA(a);
        matmul.SetTensorB(b);
        matmul.IterateAll(c);
        matmul.End();
    }

    __aicore__ void Dequantize()
    {
        // INT32 路径的结果已在 RunMatmul 直接写入 y，无需后处理。
        if (tiling.hasPerTokenScale == 0) return;
        // 读取 Matmul 库确定的当前核计算区域。
        const TCubeTiling &ct = tiling.cubeTilingData;
        const uint32_t mBlocks = QmmCeilDiv(ct.M, ct.singleCoreM);
        const uint32_t block = GetBlockIdx();
        const uint32_t mStart = (block % mBlocks) * ct.singleCoreM;
        const uint32_t nStart = (block / mBlocks) * ct.singleCoreN;
        if (mStart >= tiling.m || nStart >= tiling.n) return;
        const uint32_t rows = (mStart + ct.singleCoreM <= tiling.m) ?
            ct.singleCoreM : tiling.m - mStart;
        const uint32_t cols = (nStart + ct.singleCoreN <= tiling.n) ?
            ct.singleCoreN : tiling.n - nStart;

        // UB 每次最多处理 256 个连续通道，避免大 N 用例占满 UB。
        constexpr uint32_t kVecTile = 256;
        AscendC::TPipe pipe;
        AscendC::TBuf<> intBuf, scaleBuf, fpBuf, bf16Buf;
        pipe.InitBuffer(intBuf, kVecTile * sizeof(int32_t));
        pipe.InitBuffer(scaleBuf, kVecTile * sizeof(float));
        pipe.InitBuffer(fpBuf, kVecTile * sizeof(float));
        pipe.InitBuffer(bf16Buf, kVecTile * sizeof(bfloat16_t));
        auto intLocal = intBuf.Get<int32_t>(kVecTile);
        auto scaleLocal = scaleBuf.Get<float>(kVecTile);
        auto fpLocal = fpBuf.Get<float>(kVecTile);
        auto bf16Local = bf16Buf.Get<bfloat16_t>(kVecTile);
        // 遍历本核负责的行，再沿 N 方向以 256 元素切块。
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t col = 0; col < cols; col += kVecTile) {
                const uint32_t count = (cols - col < kVecTile) ? cols - col : kVecTile;
                const uint32_t offset = (mStart + r) * tiling.n + nStart + col;
                // 从 GM 搬 C 和对应的 scale 到 UB。
                AscendC::DataCopy(scaleLocal, scaleGm[nStart + col], count);
                AscendC::DataCopy(intLocal, c[offset], count);
                // 精确对应公式：float(C) * scale[n] * pertoken_scale[m]。
                AscendC::Cast(fpLocal, intLocal, AscendC::RoundMode::CAST_NONE, count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(fpLocal, fpLocal, scaleLocal, count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(fpLocal, fpLocal, tokenGm.GetValue(mStart + r), count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(bf16Local, fpLocal, AscendC::RoundMode::CAST_RINT, count);
                AscendC::DataCopy(outBf16[offset], bf16Local, count);
            }
        }
    }

    // GlobalTensor 是 GM 内存的“视图”，这里只保存地址/长度，不立刻搬运数据。
    AscendC::GlobalTensor<int8_t> a, b;
    AscendC::GlobalTensor<int32_t> c;
    AscendC::GlobalTensor<float> scaleGm, tokenGm;
    AscendC::GlobalTensor<bfloat16_t> outBf16;
    QmmCustomTilingData tiling;
};

extern "C" __global__ __aicore__ void qmm_custom(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale,
    GM_ADDR pertoken_scale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // 登记并读取 Host 写入的 tiling；没有它，Kernel 不知道 M/N/K 和分块方案。
    REGISTER_TILING_DEFAULT(QmmCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(QmmCustomTilingData, tilingData, tiling);
    QmmCustomKernel op;
    // TPipe 管理 NPU 内部硬件流水线、UB 缓冲和同步。
    AscendC::TPipe cubePipe;
    REGIST_MATMUL_OBJ(&cubePipe, GetSysWorkSpacePtr(), op.matmul, &tilingData.cubeTilingData);
    op.Init(x1, x2, scale, pertoken_scale, y, workspace, tilingData);
    op.RunMatmul();
    op.Dequantize();
}
