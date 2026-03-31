#!/usr/bin/env python
# -*- coding: utf-8 -*-

import subprocess

# 需要训练的单任务列表（不含 put-block-in-bowl-unseen-colors）
TASKS = [
    "align-rope",
    "assembling-kits-seq-unseen-colors",
    "packing-boxes-pairs-unseen-colors",
    "packing-shapes",
    "packing-unseen-google-objects-group",
    "packing-unseen-google-objects-seq",
    "separating-piles-unseen-colors",
    "stack-block-pyramid-seq-unseen-colors",
    "towers-of-hanoi-seq-unseen-colors",
]

# 公共参数（除 train.task 以外）
BASE_CMD = [
    "python", "train.py",
    "train.agent=GEM",
    "dataset.topdown=False",
    "dataset.num_cameras=3",
    "gem.model_name=unetl-score-vit-postLinearMul",
    "gem.pick_kernel_name=unetl",
    "gem.place_kernel_name=eunet",
    # 只在 step=20000 保存一次权重（见下文解释）
    "train.save_freq_step=20000",
    "train.data_root=/home/wuyou/GEM_code/data/gem_sim",
    "wandb.enable=False",
    "train.n_demos=100",
    "train.n_steps=20001",
    "gem.seed=1",
    "train.exp_folder=learnable_relevancy_seed1",
    "dataset.cache=True",
    "dataset.dataset_dist=standard",
    "gem.learn_relevancy=True",
    "gem.learn_place_relevancy=True",
]

def main():
    for task in TASKS:
        cmd = BASE_CMD + [f"train.task={task}"]
        print("\n====================================================")
        print(f"[RUN] Training single-task model for: {task}")
        print("[CMD]", " ".join(cmd))
        print("====================================================\n")

        # 阻塞式调用，每个任务顺序训练完再训练下一个
        ret = subprocess.run(cmd)
        if ret.returncode != 0:
            print(f"[ERROR] Training failed for task: {task}, return code = {ret.returncode}")
            # 这里可以选择 break 或 continue，根据你是否想跳过错误任务
            # break

    print("\n[Done] All tasks processed.")

if __name__ == "__main__":
    main()