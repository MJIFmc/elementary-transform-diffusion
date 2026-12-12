#!/bin/bash
# 无人值守队列：三维张量（4 种吸收方式 × 2 数据集）+ 按位条件链 + 成熟方案基线
# 日志：/tmp/unattended.log ；汇总：runs/unattended_summary.md
set -u
V=${V:-<venv>/Games/venvs/venv-torch/bin/python}
cd "$(dirname "$0")"
LOG=/tmp/unattended.log
run() {
  echo "=== $(date +%H:%M:%S) START $* ===" >> "$LOG"
  if "$@" >> "$LOG" 2>&1; then
    echo "=== $(date +%H:%M:%S) OK    $* ===" >> "$LOG"
  else
    echo "=== $(date +%H:%M:%S) FAIL  $* ===" >> "$LOG"
  fi
}

# 1) 三维张量 (H,W,灰度)：slab=沿空间行乘零；fiber=沿灰度轴乘零（逐像素）；
#    level=沿灰度轴逐层乘零（三维特有）；bits_slab=位平面张量 + 行吸收（联合建模 8 个平面）
for spec in "mnist slab" "cifar slab" "mnist level" "cifar level" \
            "mnist fiber" "cifar fiber" "mnist bits_slab" "cifar bits_slab"; do
  set -- $spec
  run "$V" train3d.py --data "$1" --mode "$2" --steps 6000
  run "$V" eval3d.py  --data "$1" --mode "$2" --n_gen 500
done

# 2) 按位条件链（上一轮提出的补救）：p7 独立模型 → p6|p7 → p5|p7,p6 → p4|p7,p6,p5
for d in mnist cifar; do
  for k in 6 5 4; do
    run "$V" train_ext.py --data "$d" --scheme chain --plane "$k" --steps 8000
  done
  run "$V" eval_ext.py --data "$d" --scheme chain --n_gen 500
done

# 3) 成熟方案对照（同骨干、同预算）：连续灰度 DDPM；逐像素掩码 + 16 类头
for d in mnist cifar; do
  run "$V" train_ext.py --data "$d" --scheme gauss --steps 8000
  run "$V" eval_ext.py  --data "$d" --scheme gauss --n_gen 500
  run "$V" train_ext.py --data "$d" --scheme maskK --steps 8000
  run "$V" eval_ext.py  --data "$d" --scheme maskK --n_gen 500
done

# 4) 汇总
run "$V" summarize_unattended.py
echo "=== $(date +%H:%M:%S) ALL DONE ===" >> "$LOG"
