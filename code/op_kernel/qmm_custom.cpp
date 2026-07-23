/*
 * Kernel 运行在 NPU：Cube 单元负责 INT8 矩阵乘法，Vector 单元负责逐元素
 * 反量化。无 pertoken_scale 时直接输出 INT32；有该输入时计算：
 * BF16(C[m,n] * scale[n] * pertoken_scale[m])。
 * GM 是全局内存，UB 是每个 AI Core 私有的高速片上缓存。
 */
#include "kernel_operator.h"
#if !defined(SPLIT_CORE_VEC)
#define ASCENDC_CUBE_ONLY
#endif
#include "lib/matmul_intf.h"

#include "qmm_custom_tiling.h"
#include "tiling_key_qmm_custom.h"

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
        if (t.hasPerTokenScale != 0) {
            tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(perToken), t.m);
            auto intermediate = reinterpret_cast<__gm__ int32_t *>(GetUserWorkspace(workspace));
            c.SetGlobalBuffer(intermediate, t.m * t.n);
            outBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y), t.m * t.n);
        } else {
            c.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(y), t.m * t.n);
        }
    }

    __aicore__ void RunMatmul()
    {
        if ASCEND_IS_AIV {
            return;
        }
        uint32_t mStart;
        uint32_t nStart;
        uint32_t rows;
        uint32_t cols;
        GetCoreRange(GetBlockIdx(), mStart, nStart, rows, cols);
        if (rows == 0 || cols == 0) {
            matmul.End();
            return;
        }
        matmul.SetOrgShape(tiling.m, tiling.n, tiling.k);
        matmul.SetSingleShape(rows, cols, tiling.k);
        matmul.SetTensorA(a[mStart * tiling.k], false);
        // FRACTAL_NZ 中每个 32 列块连续存放；题目 K 始终按 16 对齐。
        matmul.SetTensorB(b[nStart * tiling.k], false);
        matmul.IterateAll(c[mStart * tiling.n + nStart]);
        matmul.End();
    }

    __aicore__ void Dequantize(AscendC::TPipe &pipe)
    {
        // INT32 路径的结果已在 RunMatmul 直接写入 y，无需后处理。
        if (tiling.hasPerTokenScale == 0) return;
        // Vector 后处理只在 AIV 侧运行。AIC 若同时运行这里会与 AIV 重复写
        // 输出，且可能在 Cube 写完中间结果前读取 workspace。
        if ASCEND_IS_AIC {
            return;
        }
        CrossCoreWaitFlag(0x8);
        const uint32_t pairedAic = GetBlockIdx() / GetTaskRation();
        uint32_t coreMStart;
        uint32_t nStart;
        uint32_t coreRows;
        uint32_t cols;
        GetCoreRange(pairedAic, coreMStart, nStart, coreRows, cols);
        if (coreRows == 0 || cols == 0) return;
        const uint32_t rowsPerAiv = QmmCeilDiv(coreRows, GetTaskRation());
        const uint32_t mStart = coreMStart + GetSubBlockIdx() * rowsPerAiv;
        const uint32_t coreMEnd = coreMStart + coreRows;
        const uint32_t mEnd = (mStart + rowsPerAiv < coreMEnd) ?
            mStart + rowsPerAiv : coreMEnd;
        if (mStart >= mEnd) return;

        // N tile 放在外层，使同一份 per-channel scale 在所有行之间复用；
        // INT32 双缓冲用于将下一行的 MTE2 搬运与当前行计算重叠。
        constexpr uint32_t kVecTile = 4096;
        constexpr uint32_t kMaxRowsPerAiv = 416;
        AscendC::TQue<AscendC::TPosition::VECIN, 2> intQueue;
        AscendC::TQue<AscendC::TPosition::VECIN, 1> scaleQueue;
        AscendC::TBuf<AscendC::TPosition::VECCALC> fpBuf;
        AscendC::TBuf<AscendC::TPosition::VECIN> tokenBuf;
        AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueue;
        pipe.InitBuffer(intQueue, 2, kVecTile * sizeof(int32_t));
        pipe.InitBuffer(scaleQueue, 1, kVecTile * sizeof(float));
        pipe.InitBuffer(fpBuf, kVecTile * sizeof(float));
        pipe.InitBuffer(tokenBuf, kMaxRowsPerAiv * sizeof(float));
        pipe.InitBuffer(outQueue, 1, kVecTile * sizeof(bfloat16_t));
        auto tokenLocal = tokenBuf.Get<float>();
        if (tiling.m == 4096) {
            AscendC::DataCopy(tokenLocal, tokenGm[mStart], mEnd - mStart);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        for (uint32_t col = 0; col < cols; col += kVecTile) {
            const uint32_t count = (cols - col < kVecTile) ? cols - col : kVecTile;
            auto scaleLocal = scaleQueue.AllocTensor<float>();
            AscendC::DataCopy(scaleLocal, scaleGm[nStart + col], count);
            scaleQueue.EnQue(scaleLocal);
            scaleLocal = scaleQueue.DeQue<float>();

            uint32_t offset = mStart * tiling.n + nStart + col;
            auto firstIntLocal = intQueue.AllocTensor<int32_t>();
            AscendC::DataCopy(firstIntLocal, c[offset], count);
            intQueue.EnQue(firstIntLocal);
            for (uint32_t row = mStart; row < mEnd; ++row) {
                auto intLocal = intQueue.DeQue<int32_t>();
                if (row + 1 < mEnd) {
                    const uint32_t nextOffset = offset + tiling.n;
                    auto nextIntLocal = intQueue.AllocTensor<int32_t>();
                    AscendC::DataCopy(nextIntLocal, c[nextOffset], count);
                    intQueue.EnQue(nextIntLocal);
                }
                auto fpLocal = fpBuf.Get<float>();
                auto bf16Local = outQueue.AllocTensor<bfloat16_t>();
                AscendC::Cast(fpLocal, intLocal, AscendC::RoundMode::CAST_NONE, count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(fpLocal, fpLocal, scaleLocal, count);
                AscendC::PipeBarrier<PIPE_V>();
                const float tokenScale = tiling.m == 4096 ?
                    tokenLocal.GetValue(row - mStart) : tokenGm.GetValue(row);
                AscendC::Muls(fpLocal, fpLocal, tokenScale, count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(bf16Local, fpLocal, AscendC::RoundMode::CAST_RINT, count);
                outQueue.EnQue(bf16Local);
                intQueue.FreeTensor(intLocal);
                bf16Local = outQueue.DeQue<bfloat16_t>();
                AscendC::DataCopy(outBf16[offset], bf16Local, count);
                outQueue.FreeTensor(bf16Local);
                offset += tiling.n;
            }
            scaleQueue.FreeTensor(scaleLocal);
        }
    }

    __aicore__ void GetCoreRange(uint32_t coreIdx, uint32_t &mStart,
                                  uint32_t &nStart, uint32_t &rows,
                                  uint32_t &cols) const
    {
        const TCubeTiling &ct = tiling.cubeTilingData;
        const uint32_t mBlocks = QmmCeilDiv(tiling.m, ct.singleCoreM);
        const uint32_t nBlocks = QmmCeilDiv(tiling.n, ct.singleCoreN);
        uint32_t mBlock;
        uint32_t nBlock;
        if (ct.iterateOrder == 0) {
            mBlock = coreIdx % mBlocks;
            nBlock = coreIdx / mBlocks;
        } else {
            mBlock = coreIdx / nBlocks;
            nBlock = coreIdx % nBlocks;
        }
        mStart = mBlock * ct.singleCoreM;
        nStart = nBlock * ct.singleCoreN;
        if (mStart >= tiling.m || nStart >= tiling.n) {
            rows = 0;
            cols = 0;
            return;
        }
        rows = (mStart + ct.singleCoreM <= tiling.m) ?
            ct.singleCoreM : tiling.m - mStart;
        cols = (nStart + ct.singleCoreN <= tiling.n) ?
            ct.singleCoreN : tiling.n - nStart;
    }

    // GlobalTensor 是 GM 内存的“视图”，这里只保存地址/长度，不立刻搬运数据。
    AscendC::GlobalTensor<int8_t> a, b;
    AscendC::GlobalTensor<int32_t> c;
    AscendC::GlobalTensor<float> scaleGm, tokenGm;
    AscendC::GlobalTensor<bfloat16_t> outBf16;
    QmmCustomTilingData tiling;
};

template <typename DT_X1>
__global__ __aicore__ void qmm_custom(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale,
    GM_ADDR pertoken_scale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // 登记并读取 Host 写入的 tiling；没有它，Kernel 不知道 M/N/K 和分块方案。
    REGISTER_TILING_DEFAULT(QmmCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(QmmCustomTilingData, tilingData, tiling);
    QmmCustomKernel op;
    // TPipe 管理 NPU 内部硬件流水线、UB 缓冲和同步。
    AscendC::TPipe cubePipe;
    if ASCEND_IS_AIC {
        REGIST_MATMUL_OBJ(&cubePipe, GetSysWorkSpacePtr(), op.matmul,
                          &tilingData.cubeTilingData);
    }
    op.Init(x1, x2, scale, pertoken_scale, y, workspace, tilingData);
    op.RunMatmul();
    if (tilingData.hasPerTokenScale != 0) {
        if ASCEND_IS_AIC {
            CrossCoreSetFlag<0x2, PIPE_FIX>(0x8);
        }
    }
    op.Dequantize(cubePipe);
    cubePipe.Destroy();
}
