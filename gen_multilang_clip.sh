#!/bin/bash
set -e

DATA_ROOT=/home/wuyou/GEM_code/data/gem_sim/data
CLIP_TYPE=normal
TOPDOWN=False

TASKS=(
#   align-rope
#   assembling-kits-seq-unseen-colors
#   packing-boxes-pairs-unseen-colors
#   packing-shapes
#   packing-unseen-google-objects-seq
#   packing-unseen-google-objects-group
#   put-block-in-bowl-unseen-colors
#   stack-block-pyramid-seq-unseen-colors
#   separating-piles-unseen-colors
  towers-of-hanoi-seq-unseen-colors
)

for TASK in "${TASKS[@]}"; do
  for MODE in train val test; do
    echo "=== CLIP preprocess: ${TASK} (${MODE}) ==="
    python gem/clip_preprocess.py \
      ${DATA_ROOT} \
      ${TASK} \
      ${MODE} \
      ${CLIP_TYPE} \
      ${TOPDOWN}
  done
done