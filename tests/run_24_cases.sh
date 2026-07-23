#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 /path/to/qmm_smoke" >&2
    exit 2
fi

runner=$1
if [[ ! -x "$runner" ]]; then
    echo "runner is not executable: $runner" >&2
    exit 2
fi

# 题目固定的 12 个 shape。每个 shape 先跑 INT32，再跑 BF16，所以输出顺序
# 与云端成绩页面的 24 个耗时一一对应。
shapes=(
    "1 4096 4096"
    "1 4096 6144"
    "1 4096 24576"
    "1 12288 4096"
    "50 4096 4096"
    "50 4096 6144"
    "50 4096 24576"
    "50 12288 4096"
    "4096 4096 4096"
    "4096 4096 6144"
    "4096 4096 24576"
    "4096 12288 4096"
)

case_id=1
for shape in "${shapes[@]}"; do
    echo "[case ${case_id}/24] M/K/N=${shape// /\/} mode=int32"
    "$runner" $shape int32
    ((case_id += 1))

    echo "[case ${case_id}/24] M/K/N=${shape// /\/} mode=bf16"
    "$runner" $shape bf16
    ((case_id += 1))
done

echo "All 24 QmmCustom cases passed."
