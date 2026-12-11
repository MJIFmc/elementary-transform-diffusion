#!/bin/bash
# 全流程：四个方案训练 → 评估。用法: bash run_all.sh [训练步数]
set -e
V=${V:-python}
STEPS=${1:-12000}
cd "$(dirname "$0")"
for s in gauss mask elem elem_small; do
    echo "======== 训练 $s ========"
    "$V" train.py --scheme "$s" --steps "$STEPS"
done
echo "======== 评估 ========"
"$V" evaluate.py
echo "======== 全部完成 ========"
