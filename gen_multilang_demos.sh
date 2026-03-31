#!/bin/bash
set -e

DATA_ROOT=/home/wuyou/GEM_code/data/gem_sim
N_TRAIN=100   # 每任务 train demos 个数
N_VAL=50
N_TEST=50

TASKS_TRAIN=(
  align-rope
  assembling-kits-seq-unseen-colors
  packing-boxes-pairs-unseen-colors
  packing-shapes
  packing-unseen-google-objects-seq
  packing-unseen-google-objects-group
  put-block-in-bowl-unseen-colors
  stack-block-pyramid-seq-unseen-colors
  separating-piles-unseen-colors
  towers-of-hanoi-seq-unseen-colors
)

# 如果你想完全对齐 MULTI_TASKS['multi-language-conditioned']['train'],
# 可以把上面列表扩展为完整那一组。

# 生成 train/val/test
for TASK in "${TASKS_TRAIN[@]}"; do
  echo "=== Generating demos for task: $TASK (train) ==="
  python cliport/demos.py \
    data_root=${DATA_ROOT} \
    n=${N_TRAIN} \
    task=${TASK} \
    mode=train \
    disp=False

  echo "=== Generating demos for task: $TASK (val) ==="
  python cliport/demos.py \
    data_root=${DATA_ROOT} \
    n=${N_VAL} \
    task=${TASK} \
    mode=val \
    disp=False

  echo "=== Generating demos for task: $TASK (test) ==="
  python cliport/demos.py \
    data_root=${DATA_ROOT} \
    n=${N_TEST} \
    task=${TASK} \
    mode=test \
    disp=False
done
