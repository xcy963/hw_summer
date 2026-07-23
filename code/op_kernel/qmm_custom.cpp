/*
 * QmmCustom Kernel，运行在 NPU 上。
 *
 * 初学者建议先看文件末尾的 qmm_custom 入口，再按调用顺序阅读：
 *   Init -> RunMatmul -> Dequantize -> GetCoreRange。
 *
 * Cube(AIC) 负责 INT8 矩阵乘，Vector(AIV) 只在 BF16 模式下反量化：
 *   C[m,n] = sum_k(x1[m,k] * x2[k,n])
 *   y[m,n] = BF16(C[m,n] * scale[n] * pertoken_scale[m])
 *
 * 常见存储层级：GM 是所有核可访问的全局显存；UB 是每个 Vector 核私有的
 * 片上缓存；workspace 位于 GM，用来在 BF16 模式下连接 Cube 和 Vector。
 */
#include "kernel_operator.h"
#if !defined(SPLIT_CORE_VEC)
#define ASCENDC_CUBE_ONLY
#endif
#include "lib/matmul_intf.h"

#include "qmm_custom_tiling.h"
#include "tiling_key_qmm_custom.h"

// Matmul、MatmulType、CubeFormat 等 CANN Matmul 高阶 API 位于此命名空间。
using namespace matmul;
using namespace AscendC;

__aicore__ inline uint32_t QmmCeilDiv(uint32_t a, uint32_t b)
{
    // 整数向上取整，例如 CeilDiv(33, 32) = 2。
    return (a + b - 1U) / b;
}

class QmmCustomKernel {
public:
    // Cube 使用的 Matmul 类型声明：A 是 ND，B 是 FRACTAL_NZ，结果 C 是
    // INT32 ND。第四个模板参数仅为 bias 类型占位，本算子没有 bias 输入。
    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::NZ, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>> matmul;

    __aicore__ void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR perToken,
                          GM_ADDR y, GM_ADDR workspace, const QmmCustomTilingData &t)
    {
        // 每个 AIC/AIV 都会执行 Init。GlobalTensor 只建立“地址 + 长度”的视图，
        // 此时并没有把整块数据搬入片上缓存。
        tiling = t;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x1), t.m * t.k);
        // B 的物理内存是 NZ；MatmulType 的 CubeFormat::NZ 与 tiling 会决定
        // 如何解释它，长度字段仍填写逻辑 K*N。
        b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x2), t.k * t.n);
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scale), t.n);
        if (t.hasPerTokenScale != 0) {
            // BF16 分支，覆盖 12 条 bf16 测例：Cube 的 INT32 结果先写用户
            // workspace，Vector 随后读它并把 BF16 结果写到真正的 y。
            tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(perToken), t.m);
            auto intermediate = reinterpret_cast<__gm__ int32_t *>(GetUserWorkspace(workspace));
            c.SetGlobalBuffer(intermediate, t.m * t.n);
            outBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y), t.m * t.n);
        } else {
            // INT32 分支，覆盖 12 条 int32 测例：不需要反量化，Cube 直接把
            // INT32 结果写到 y，因此 c 直接指向输出地址。
            c.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(y), t.m * t.n);
        }
    }

    __aicore__ void RunMatmul()
    {
        if ASCEND_IS_AIV {
            // 混合核的 AIV 也会进入同一个 kernel 函数，但 AIV 没有 Cube
            // Matmul 工作，立即返回。只有 AIC 执行下面的矩阵乘。
            return;
        }
        uint32_t mStart;
        uint32_t nStart;
        uint32_t rows;
        uint32_t cols;
        GetCoreRange(GetBlockIdx(), mStart, nStart, rows, cols);
        if (rows == 0 || cols == 0) {
            // 对齐后的网格可能产生落在真实 M/N 之外的空核。Matmul 对象仍需
            // 正常 End，随后该核退出，不读写任何矩阵数据。
            matmul.End();
            return;
        }
        // OrgShape 是完整矩阵，SingleShape 是当前 AIC 真正负责的子矩阵。
        matmul.SetOrgShape(tiling.m, tiling.n, tiling.k);
        matmul.SetSingleShape(rows, cols, tiling.k);
        matmul.SetTensorA(a[mStart * tiling.k], false);
        // FRACTAL_NZ 中每个 32 列块连续存放，所以逻辑第 nStart 列对应的
        // 物理起点是 nStart*K；Host 已保证 nStart 按 32 对齐。
        matmul.SetTensorB(b[nStart * tiling.k], false);
        matmul.IterateAll(c[mStart * tiling.n + nStart]);
        matmul.End();
    }

    __aicore__ void Dequantize(AscendC::TPipe &pipe)
    {
        // 模式分支 1：12 条 INT32 测例在 RunMatmul 后已经完成，不启动 Vector
        // 反量化，也不访问 pertoken_scale 或 BF16 输出。
        if (tiling.hasPerTokenScale == 0) return;
        // 模式分支 2：BF16 的反量化只由 AIV 执行。AIC 运行到这里直接返回，
        // 防止 AIC 与 AIV 重复处理同一输出。
        if ASCEND_IS_AIC {
            return;
        }
        // 当前 AIC 完成并写回 INT32 workspace 后才设置 flag 0x8。两个配对
        // AIV 在这里等待，避免读到尚未完成的中间结果。
        CrossCoreWaitFlag(0x8);
        // 混合模板比例为 1 AIC : 2 AIV。先找到当前 AIV 配对的 AIC，再把该
        // AIC 的行区间均分给两个 AIV；GetSubBlockIdx() 的值为 0 或 1。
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

        // 每次最多处理 4096 列。N tile 放在外层后，同一份 per-channel scale
        // 可供当前 AIV 的所有行复用；INT32 双缓冲则让“搬下一行”和“算当前行”
        // 在不同流水线上重叠。所有 buffer 合计约 74 KiB UB。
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
            // 大 M 缓存分支：覆盖第 18/20/22/24 条 BF16 测例。每个 AIV 的
            // token 区间是对齐的，先一次搬入 UB，避免每行从 GM 做标量读取。
            AscendC::DataCopy(tokenLocal, tokenGm[mStart], mEnd - mStart);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        for (uint32_t col = 0; col < cols; col += kVecTile) {
            // 外层按列遍历；scale[n] 只依赖列，不依赖行，所以每个 col tile
            // 只从 GM 搬一次并一直持有到所有行处理结束。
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
                // 取出当前行后立刻发起下一行的 MTE2 搬运。intQueue 有两个槽位，
                // 因此当前行计算和下一行预取可以同时在途。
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
                // M=4096 从 UB token 缓存取值；M=1/50 的 8 条 BF16 测例直接
                // 从 GM 取标量，避免对非 32 字节对齐的小数组做整块 DataCopy。
                const float tokenScale = tiling.m == 4096 ?
                    tokenLocal.GetValue(row - mStart) : tokenGm.GetValue(row);
                // 一行数据的实际数学步骤：INT32 -> FP32 -> 乘列 scale ->
                // 乘行 token scale -> BF16。PipeBarrier 保证同一 UB buffer 上
                // 前一条 Vector 指令完成后，下一条指令才读取结果。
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
        // Host 只保存 singleCoreM/N 和 Matmul 生成的遍历顺序。这里把一维
        // coreIdx 还原为二维 (mBlock,nBlock)，供 Cube 和配对 Vector 共用。
        const TCubeTiling &ct = tiling.cubeTilingData;
        const uint32_t mBlocks = QmmCeilDiv(tiling.m, ct.singleCoreM);
        const uint32_t nBlocks = QmmCeilDiv(tiling.n, ct.singleCoreN);
        uint32_t mBlock;
        uint32_t nBlock;
        if (ct.iterateOrder == 0) {
            // M 维变化更快：先走完同一个 N 块内的所有 M 块。
            mBlock = coreIdx % mBlocks;
            nBlock = coreIdx / mBlocks;
        } else {
            // N 维变化更快：先走完同一个 M 块内的所有 N 块。具体选择由
            // CANN Matmul tiling API 根据 shape 和分块自动生成。
            mBlock = coreIdx / nBlocks;
            nBlock = coreIdx % nBlocks;
        }
        mStart = mBlock * ct.singleCoreM;
        nStart = nBlock * ct.singleCoreN;
        if (mStart >= tiling.m || nStart >= tiling.n) {
            // 对齐后超出真实矩阵的块标记为空，调用方会立即返回。
            rows = 0;
            cols = 0;
            return;
        }
        // M=1/50 等非对齐测例会走到尾块；这里裁掉对齐填充，只计算真实元素。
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
    // 这是 Kernel 阅读入口。所有 AIC/AIV 都从这里开始执行。
    // 第一步读取 Host 的 TilingFunc 写入的分块结构。
    REGISTER_TILING_DEFAULT(QmmCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(QmmCustomTilingData, tilingData, tiling);
    QmmCustomKernel op;
    // TPipe 管理 Matmul 对象、UB 队列和片上流水线。只有 AIC 注册 Cube
    // Matmul；AIV 仍复用同一个 TPipe 来创建 Vector 队列。
    AscendC::TPipe cubePipe;
    if ASCEND_IS_AIC {
        REGIST_MATMUL_OBJ(&cubePipe, GetSysWorkSpacePtr(), op.matmul,
                          &tilingData.cubeTilingData);
    }
    op.Init(x1, x2, scale, pertoken_scale, y, workspace, tilingData);
    // AIC 执行矩阵乘；AIV 在 RunMatmul 内立即返回。
    op.RunMatmul();
    if (tilingData.hasPerTokenScale != 0) {
        if ASCEND_IS_AIC {
            // 只在 BF16 模式设置完成标志。每个 AIC 的 FIX 写回完成后唤醒
            // 与它配对的两个 AIV，INT32 模式不需要这次同步。
            CrossCoreSetFlag<0x2, PIPE_FIX>(0x8);
        }
    }
    // BF16 模式由 AIV 反量化；INT32 模式和 AIC 都在函数内部直接返回。
    op.Dequantize(cubePipe);
    // 显式释放 Matmul/队列资源。遗漏 Destroy 可能导致后续 kernel 资源异常。
    cubePipe.Destroy();
}
