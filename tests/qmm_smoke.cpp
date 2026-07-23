#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_qmm_custom.h"

// 这个程序从 CPU 侧通过 ACLNN 调用已安装的 QmmCustom 算子。它不是 kernel
// 的一部分，作用类似普通项目里的单元测试 main 函数。
#define ACL_OK(expr) do { \
    const auto rc = (expr); \
    if (rc != 0) { \
        std::fprintf(stderr, "%s failed: %d\n", #expr, static_cast<int>(rc)); \
        return false; \
    } \
} while (0)

static aclTensor *CreateTensor(const std::vector<int64_t> &shape,
                               aclDataType dtype, void *deviceData)
{
    return aclCreateTensor(shape.data(), shape.size(), dtype, nullptr, 0,
                           ACL_FORMAT_ND, shape.data(), shape.size(), deviceData);
}

// 测试使用可以精确表示的 scale，因此可以直接比较 BF16 的 16 位编码。
static uint16_t FloatToBf16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<uint16_t>(bits >> 16U);
}

static int8_t WeightForColumn(int64_t col)
{
    static constexpr int8_t values[] = {-3, -2, -1, 1, 2, 3};
    return values[(col / 32) % 6];
}

static float ScaleForColumn(int64_t col)
{
    return ((col / 32) & 1) == 0 ? 0.5F : -0.25F;
}

static float ScaleForRow(int64_t row)
{
    return (row & 1) == 0 ? 0.5F : -0.25F;
}

static bool RunCase(int64_t m, int64_t k, int64_t n, bool perToken,
                    aclrtStream stream)
{
    // A 全为 1。B 每个 FRACTAL_NZ 32 列物理块使用不同的正负常数，这样既
    // 容易计算 CPU 期望值，又能发现 nStart*K 或 NZ 分块偏移错误。
    std::vector<int8_t> hostA(m * k, 1);
    std::vector<int8_t> hostB(k * n);
    std::vector<float> hostScale(n);
    std::vector<float> hostToken(m);
    for (int64_t col = 0; col < n; col += 32) {
        const size_t begin = static_cast<size_t>(col * k);
        const size_t end = static_cast<size_t>((col + 32) * k);
        std::fill(hostB.begin() + begin, hostB.begin() + end,
                  WeightForColumn(col));
    }
    for (int64_t col = 0; col < n; ++col) {
        hostScale[col] = ScaleForColumn(col);
    }
    for (int64_t row = 0; row < m; ++row) {
        hostToken[row] = ScaleForRow(row);
    }

    const size_t outBytes = static_cast<size_t>(m * n) *
        (perToken ? sizeof(uint16_t) : sizeof(int32_t));
    void *aDev = nullptr;
    void *bDev = nullptr;
    void *scaleDev = nullptr;
    void *tokenDev = nullptr;
    void *outDev = nullptr;
    ACL_OK(aclrtMalloc(&aDev, hostA.size(), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_OK(aclrtMalloc(&bDev, hostB.size(), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_OK(aclrtMalloc(&scaleDev, hostScale.size() * sizeof(float),
                      ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_OK(aclrtMalloc(&tokenDev, hostToken.size() * sizeof(float),
                      ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_OK(aclrtMalloc(&outDev, outBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_OK(aclrtMemcpy(aDev, hostA.size(), hostA.data(), hostA.size(),
                      ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_OK(aclrtMemcpy(bDev, hostB.size(), hostB.data(), hostB.size(),
                      ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_OK(aclrtMemcpy(scaleDev, hostScale.size() * sizeof(float), hostScale.data(),
                      hostScale.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_OK(aclrtMemcpy(tokenDev, hostToken.size() * sizeof(float), hostToken.data(),
                      hostToken.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));

    aclTensor *a = CreateTensor({m, k}, ACL_INT8, aDev);
    aclTensor *b = CreateTensor({k, n}, ACL_INT8, bDev);
    aclTensor *scale = CreateTensor({n}, ACL_FLOAT, scaleDev);
    aclTensor *token = CreateTensor({m}, ACL_FLOAT, tokenDev);
    aclTensor *out = CreateTensor({m, n}, perToken ? ACL_BF16 : ACL_INT32, outDev);

    // ACLNN 固定分两步调用。第一步会触发 InferShape/InferDataType/TilingFunc，
    // 返回 workspace 大小和 executor；第二步才真正下发 NPU kernel。
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    ACL_OK(aclnnQmmCustomGetWorkspaceSize(a, b, scale,
        perToken ? token : nullptr, out, &workspaceSize, &executor));
    void *workspace = nullptr;
    ACL_OK(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_OK(aclnnQmmCustom(workspace, workspaceSize, executor, stream));
    ACL_OK(aclrtSynchronizeStream(stream));

    bool pass = true;
    size_t mismatches = 0;
    if (perToken) {
        std::vector<uint16_t> hostOut(m * n);
        ACL_OK(aclrtMemcpy(hostOut.data(), outBytes, outDev, outBytes,
                          ACL_MEMCPY_DEVICE_TO_HOST));
        for (int64_t row = 0; row < m; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                const float expectedFloat = static_cast<float>(k) *
                    static_cast<float>(WeightForColumn(col)) *
                    ScaleForColumn(col) * ScaleForRow(row);
                const uint16_t expected = FloatToBf16(expectedFloat);
                const size_t offset = static_cast<size_t>(row * n + col);
                if (hostOut[offset] != expected) {
                    if (mismatches < 8) {
                        std::fprintf(stderr,
                            "bf16 mismatch [%ld,%ld]: got=%04x expected=%04x (%g)\n",
                            row, col, hostOut[offset], expected, expectedFloat);
                    }
                    ++mismatches;
                }
            }
        }
        pass = mismatches == 0;
        std::printf("mismatches=%zu/%zu\n", mismatches, hostOut.size());
    } else {
        std::vector<int32_t> hostOut(m * n);
        ACL_OK(aclrtMemcpy(hostOut.data(), outBytes, outDev, outBytes,
                          ACL_MEMCPY_DEVICE_TO_HOST));
        for (int64_t row = 0; row < m; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                const int32_t expected = static_cast<int32_t>(k) *
                    WeightForColumn(col);
                const size_t offset = static_cast<size_t>(row * n + col);
                if (hostOut[offset] != expected) {
                    if (mismatches < 8) {
                        std::fprintf(stderr,
                            "int32 mismatch [%ld,%ld]: got=%d expected=%d\n",
                            row, col, hostOut[offset], expected);
                    }
                    ++mismatches;
                }
            }
        }
        pass = mismatches == 0;
        std::printf("mismatches=%zu/%zu\n", mismatches, hostOut.size());
    }

    std::printf("M=%ld K=%ld N=%ld mode=%s workspace=%lu: %s\n",
        m, k, n, perToken ? "bf16" : "int32", workspaceSize,
        pass ? "PASS" : "FAIL");

    aclDestroyTensor(a);
    aclDestroyTensor(b);
    aclDestroyTensor(scale);
    aclDestroyTensor(token);
    aclDestroyTensor(out);
    aclrtFree(aDev);
    aclrtFree(bDev);
    aclrtFree(scaleDev);
    aclrtFree(tokenDev);
    aclrtFree(outDev);
    aclrtFree(workspace);
    return pass;
}

int main(int argc, char **argv)
{
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s M K N int32|bf16\n", argv[0]);
        return 2;
    }
    const int64_t m = std::strtoll(argv[1], nullptr, 10);
    const int64_t k = std::strtoll(argv[2], nullptr, 10);
    const int64_t n = std::strtoll(argv[3], nullptr, 10);
    const std::string mode = argv[4];
    if (m <= 0 || k <= 0 || n <= 0 || (n % 32) != 0 ||
        (mode != "int32" && mode != "bf16")) {
        std::fprintf(stderr, "invalid arguments\n");
        return 2;
    }

    const char *deviceText = std::getenv("QMM_DEVICE_ID");
    const int32_t deviceId = deviceText == nullptr ? 0 :
        static_cast<int32_t>(std::strtol(deviceText, nullptr, 10));
    aclError rc = aclInit(nullptr);
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "aclInit failed: %d\n", rc);
        return 1;
    }
    rc = aclrtSetDevice(deviceId);
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "aclrtSetDevice(%d) failed: %d\n", deviceId, rc);
        aclFinalize();
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        aclrtResetDevice(deviceId);
        aclFinalize();
        return 1;
    }

    const bool pass = RunCase(m, k, n, mode == "bf16", stream);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return pass ? 0 : 1;
}
