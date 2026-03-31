#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
批量在线测试单任务 GEM 模型。

对 TASKS 列表中的每个任务 T，调用：

python cliport/eval.py \
  eval_task=T \
  model_task=T \
  agent=GEM \
  mode=test \
  n_demos=100 \
  train_demos=100 \
  checkpoint_type=steps_20000-train \
  exp_folder=learnable_relevancy_seed0 \
  gem.model_name=unetl-score-vit-postLinearMul \
  gem.pick_kernel_name=unetl \
  gem.place_kernel_name=eunet \
  dataset.topdown=False \
  dataset.use_image_goal=True \
  dataset.clip_type=normal \
  dataset.image_text_ratio=0.2 \
  dataset.use_augment=True \
  data_root=/home/wuyou/GEM_code/data/gem_sim \
  data_dir=/home/wuyou/GEM_code/data/gem_sim/data \
  wandb.enable=False \
  disp=False  # 如需看 GUI，可改为 True
"""

import os
import subprocess

# 需要在线测试的任务（包含 align-rope 等）
TASKS = [
    # "align-rope",
    # "assembling-kits-seq-unseen-colors",
    "packing-boxes-pairs-unseen-colors",
    # "packing-shapes",
    # "packing-unseen-google-objects-group",
    # "packing-unseen-google-objects-seq",
    # "separating-piles-unseen-colors",
    # "stack-block-pyramid-seq-unseen-colors",
    # "towers-of-hanoi-seq-unseen-colors",
    # "put-block-in-bowl-unseen-colors",  # 如果不想测这个，可以删掉这一行
]

# 是否显示 PyBullet GUI：True 为可视化，False 为不显示窗口、只计算指标
DISP = False

BASE_CMD = [
    "python", "cliport/eval.py",
    # 通用参数
    "agent=GEM",
    "mode=test",
    "n_demos=50",
    "train_demos=100",
    "checkpoint_type=steps_20000-train",   # 匹配 steps_20000-train.pt
    "exp_folder=learnable_relevancy_seed1",

    "gem.model_name=unetl-score-vit-postLinearMul",
    "gem.pick_kernel_name=unetl",
    "gem.place_kernel_name=eunet",

    "dataset.topdown=False",
    "dataset.use_image_goal=True",
    "dataset.clip_type=normal",
    "dataset.image_text_ratio=0.2",
    "dataset.use_augment=True",

    "data_root=/home/wuyou/GEM_code/data/gem_sim",
    "data_dir=/home/wuyou/GEM_code/data/gem_sim/data",

    "wandb.enable=False",
    # disp 在下面根据 DISP 变量设置
]

def main():
    # 环境变量：禁用 wandb，并指定一个可写的 tmp 目录
    base_env = os.environ.copy()
    base_env["WANDB_DISABLED"] = "true"

    # 确保 tmp 目录存在（你也可以改成自己喜欢的路径）
    tmp_dir = "/home/wuyou/tmp"
    os.makedirs(tmp_dir, exist_ok=True)
    base_env.setdefault("TMPDIR", tmp_dir)
    base_env.setdefault("TEMP", tmp_dir)
    base_env.setdefault("TMP", tmp_dir)

    for task in TASKS:
        # 确认该任务的 test 数据集存在
        data_root = "/home/wuyou/GEM_code/data/gem_sim/data"
        dataset_path = os.path.join(data_root, f"{task}-test")
        if not os.path.exists(dataset_path):
            print(f"[Skip] Dataset not found for task '{task}': {dataset_path}")
            continue

        # eval_task 和 model_task 都设为单任务名
        cmd = BASE_CMD + [
            f"eval_task={task}",
            f"model_task={task}",
            f"disp={str(DISP)}",
        ]

        print("\n====================================================")
        print(f"[RUN] Online eval for single-task model: {task}")
        print("[CMD]", " ".join(cmd))
        print("====================================================\n")

        ret = subprocess.run(cmd, env=base_env)
        if ret.returncode != 0:
            print(f"[ERROR] Eval failed for task: {task}, return code = {ret.returncode}")
            # 按需决定是否中断；这里选择继续其它任务
            # break

    print("\n[Done] All tasks processed (existing datasets only).")

if __name__ == "__main__":
    main()