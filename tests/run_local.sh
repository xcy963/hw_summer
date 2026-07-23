#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/.." && pwd)
work_dir=${QMM_WORK_DIR:-/tmp/qmm-custom-local}
build_dir="$work_dir/build"
install_dir="$work_dir/opp"
runner="$work_dir/qmm_smoke"

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "ASCEND_HOME_PATH is not set." >&2
    echo "Run: source /path/to/Ascend/ascend-toolkit/set_env.sh" >&2
    exit 1
fi

# 云端分支编译目标是 ascend910b，不能直接在本机 ascend910_93 上运行。
if ! grep -q 'set(ASCEND_COMPUTE_UNIT ascend910_93)' "$repo_root/code/CMakeLists.txt"; then
    echo "This is not the local-ascend910-93 branch." >&2
    echo "Run: git switch local-ascend910-93" >&2
    exit 1
fi

mkdir -p "$work_dir"

echo "[1/5] Configure operator build"
cmake -S "$repo_root/code" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release

echo "[2/5] Compile Host, Kernel and operator package"
cmake --build "$build_dir" --target binary --parallel "${QMM_BUILD_JOBS:-8}"
cmake --build "$build_dir" --target package --parallel "${QMM_BUILD_JOBS:-8}"

package="$build_dir/custom_opp_ubuntu_aarch64.run"
if [[ ! -x "$package" ]]; then
    echo "operator package was not generated: $package" >&2
    exit 1
fi

echo "[3/5] Install operator into an isolated temporary OPP directory"
"$package" --quiet --install-path="$install_dir"
custom_opp="$install_dir/vendors/custom"

echo "[4/5] Compile ACLNN correctness runner"
g++ -std=c++17 -O2 "$script_dir/qmm_smoke.cpp" -o "$runner" \
    -I"$ASCEND_HOME_PATH/aarch64-linux/include" \
    -I"$custom_opp/op_api/include" \
    -L"$ASCEND_HOME_PATH/aarch64-linux/lib64" \
    -L"$custom_opp/op_api/lib" \
    -Wl,-rpath,"$ASCEND_HOME_PATH/aarch64-linux/lib64" \
    -Wl,-rpath,"$custom_opp/op_api/lib" \
    -lcust_opapi -lascendcl -lnnopbase -lopapi -ldl -lpthread

# CANN 生成的脚本会读取这两个旧值；在全新终端配合 set -u 时需先定义为空。
export ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH:-}
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
# set_env.bash 让运行时同时找到自定义算子的注册信息、kernel 和 ACLNN so。
source "$custom_opp/bin/set_env.bash"

mode=${1:-smoke}
echo "[5/5] Run correctness test: $mode"
case "$mode" in
    smoke)
        "$runner" 50 4096 4096 int32
        "$runner" 50 4096 4096 bf16
        ;;
    all)
        "$script_dir/run_24_cases.sh" "$runner"
        ;;
    single)
        if [[ $# -ne 5 ]]; then
            echo "usage: $0 single M K N int32|bf16" >&2
            exit 2
        fi
        "$runner" "$2" "$3" "$4" "$5"
        ;;
    *)
        echo "usage: $0 [smoke|all|single M K N int32|bf16]" >&2
        exit 2
        ;;
esac
