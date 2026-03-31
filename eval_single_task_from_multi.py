#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Offline evaluation of a multi-task TARL model on a single CLIPort task.

Example: evaluate a multi-language-conditioned checkpoint on
  put-block-in-bowl-unseen-colors-test.

For each sample from RavensDataset (mode='test'):
  - Forward pick / place once (no augmentation).
  - Argmax over SE(2) grid to get predicted pick / place.
  - Compare with ground-truth pixel + angle.
  - Count success if both pick and place are within given tolerances.

This gives a proxy success rate on that specific task.
"""

import os
import numpy as np
import torch
from omegaconf import OmegaConf

from cliport.dataset import RavensDataset
from gem.gem_lang_goal import GEMAgent
from gem.parser import parse_instruction


# ----------------- 配置：根据你的实验改一下 -----------------
# 多任务训练实验目录（有 config.yaml 和 checkpoints/）
EXP_DIR = "/home/wuyou/GEM_code/gem_multi_seed0/multi-language-conditioned-n-train100/GEM-unetl-score-vit-postLinearMul-3-unetl-eunet-ParTrue-TopdownFalse-CropTrue-Ratio0.2-Vlmnormal-augTrue"

# 要评估的 checkpoint
CKPT_PATH = os.path.join(
    EXP_DIR,
    "checkpoints",
    "steps=600000.pt",   # 如果你最后的模型是 600000 步，填这里；否则改成相应名字
)

# 数据根目录（与你训练时的 train.data_root 一致）
DATA_ROOT = "/home/wuyou/GEM_code/data/gem_sim"
DATA_DIR = os.path.join(DATA_ROOT, "data")

# 想测试的任务名与 split
TASK_NAME = "put-block-in-bowl-unseen-colors"
SPLIT = "test"    # 只测试不验证 => 用 test split

# 评估多少个样本（可以设大一点，比如 2000 或所有 episode）
N_EVAL = 2000

# 误差容差
PIXEL_TOL = 8                  # 像素 L2 距离容差
ANGLE_TOL = np.pi       # 角度容差（10°）
# --------------------------------------------------------------


def load_cfg_for_agent(exp_dir: str) -> OmegaConf:
    """加载多任务训练时的 config，用于构建 GEMAgent。"""
    cfg_path = os.path.join(exp_dir, "config.yaml")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    cfg = OmegaConf.load(cfg_path)
    return cfg


def build_dataset_for_task(cfg_agent: OmegaConf, task_name: str, split: str) -> RavensDataset:
    """构造单任务 RavensDataset，用于取样本测试."""
    # 拷贝一份 cfg，用于 dataset，改成单任务名
    cfg_ds = OmegaConf.create(OmegaConf.to_container(cfg_agent, resolve=True))
    cfg_ds["task"] = task_name
    cfg_ds["train"]["task"] = task_name
    # 单任务数据类型通常是 'simulation' 或 'transporter'，但关系不大
    if "type" in cfg_ds["dataset"]:
        cfg_ds["dataset"]["type"] = "simulation"

    path = os.path.join(DATA_DIR, f"{task_name}-{split}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset path not found: {path}")

    ds = RavensDataset(path, cfg_ds, n_demos=0, augment=False)
    print(f"[Eval] Loaded dataset: {path}, n_episodes={ds.n_episodes}")
    return ds


def build_agent(cfg_agent: OmegaConf) -> GEMAgent:
    """从多任务 config 和 checkpoint 构造 GEMAgent."""
    name = f"{cfg_agent['train']['task']}-GEM-{cfg_agent['train']['n_demos']}"
    agent = GEMAgent(name, cfg_agent, train_ds=None, test_ds=None)
    device = agent.device_type
    agent.load(CKPT_PATH)
    agent.to(device)
    agent.eval()
    print(f"[Eval] Loaded agent from: {CKPT_PATH}")
    return agent


def se2_argmax_pick(pick_conf: np.ndarray):
    """pick_conf: [H,W,R] 概率分布，返回 (y,x,theta)."""
    argmax = np.argmax(pick_conf)
    H, W, R = pick_conf.shape
    y, x, r = np.unravel_index(argmax, (H, W, R))
    theta = r * (2 * np.pi / R)
    return (y, x, theta)


def se2_argmax_place(place_conf: np.ndarray):
    """place_conf: [H,W,R] 概率分布，返回 (y,x,theta)."""
    argmax = np.argmax(place_conf)
    H, W, R = place_conf.shape
    y, x, r = np.unravel_index(argmax, (H, W, R))
    theta = r * (2 * np.pi / R)
    return (y, x, theta)


ANGLE_INSENSITIVE_TASKS = {
    "put-block-in-bowl-seen-colors",
    "put-block-in-bowl-unseen-colors",
    # 你认为不看角度的其它任务也可以加进来
}

def eval_once(agent: GEMAgent, sample: dict, task_name: str):
    """对单个 sample 做一次推理，返回 pick/place 是否在容差内命中."""
    img = sample["img"]                     # [H,W,6]
    clip_features = sample["clip_features"] # [H,W,C]
    lang_goal = sample["lang_goal"]
    p0_gt = sample["p0"]                    # [y,x]
    p0_theta_gt = sample["p0_theta"]
    p1_gt = sample["p1"]
    p1_theta_gt = sample["p1_theta"]

    # 输入的 clip map：训练/推理时是把单通道重复成 3 通道
    clip_pick = np.repeat(clip_features, 3, axis=-1)
    clip_place = np.repeat(clip_features, 3, axis=-1)

    # 子句解析
    p0_lan, p1_lan = parse_instruction(task_name, lang_goal)

    # ---------- pick ----------
    with torch.no_grad():
        pick_conf = agent.attention.forward(
            img, clip_pick, p0_lan, softmax=True
        )  # [H,W,R]
    p0_pred_y, p0_pred_x, p0_pred_theta = se2_argmax_pick(pick_conf)

    # ---------- place ----------
    with torch.no_grad():
        place_conf = agent.transport.forward(
            img, clip_place, p1_lan, (p0_pred_y, p0_pred_x), softmax=True
        )  # [H,W,R]
    p1_pred_y, p1_pred_x, p1_pred_theta = se2_argmax_place(place_conf)

    # ---------- 计算像素与角度误差 ----------
    p0_err = np.linalg.norm(np.array(p0_gt) - np.array([p0_pred_y, p0_pred_x]))
    p1_err = np.linalg.norm(np.array(p1_gt) - np.array([p1_pred_y, p1_pred_x]))

    def angle_diff(a, b):
        d = (a - b + np.pi) % (2 * np.pi) - np.pi
        return np.abs(d)

    p0_theta_err = angle_diff(p0_theta_gt, p0_pred_theta)
    p1_theta_err = angle_diff(p1_theta_gt, p1_pred_theta)

    # ---------- 是否考虑角度 ----------
    ignore_angle = task_name in ANGLE_INSENSITIVE_TASKS

    if ignore_angle:
        pick_hit = (p0_err <= PIXEL_TOL)
        place_hit = (p1_err <= PIXEL_TOL)
    else:
        pick_hit = (p0_err <= PIXEL_TOL) and (p0_theta_err <= ANGLE_TOL)
        place_hit = (p1_err <= PIXEL_TOL) and (p1_theta_err <= ANGLE_TOL)

    return pick_hit, place_hit


def main():
    print("========== Single-task offline eval (from multi-task model) ==========")
    print(f"[Eval] EXP_DIR   = {EXP_DIR}")
    print(f"[Eval] CKPT_PATH = {CKPT_PATH}")
    print(f"[Eval] TASK      = {TASK_NAME}, SPLIT = {SPLIT}")
    print(f"[Eval] N_EVAL    = {N_EVAL}")

    cfg_agent = load_cfg_for_agent(EXP_DIR)
    ds = build_dataset_for_task(cfg_agent, TASK_NAME, SPLIT)
    agent = build_agent(cfg_agent)

    num_pick_hit = 0
    num_place_hit = 0
    num_both_hit = 0

    for i in range(N_EVAL):
        # 单任务 RavensDataset.get_sample() 直接返回 sample 字典
        sample = ds.get_sample()

        pick_hit, place_hit = eval_once(agent, sample, TASK_NAME)

        if pick_hit:
            num_pick_hit += 1
        if place_hit:
            num_place_hit += 1
        if pick_hit and place_hit:
            num_both_hit += 1

        if (i + 1) % 100 == 0:
            print(f"[{i+1}/{N_EVAL}] "
                  f"pick_hit={num_pick_hit/(i+1):.3f}, "
                  f"place_hit={num_place_hit/(i+1):.3f}, "
                  f"both_hit={num_both_hit/(i+1):.3f}")

    print("========== Eval Summary ==========")
    print(f"Task         : {TASK_NAME}-{SPLIT}")
    print(f"N_EVAL       : {N_EVAL}")
    print(f"Pixel tol    : {PIXEL_TOL}, Angle tol: {ANGLE_TOL:.3f} rad")
    print(f"Pick hit rate: {num_pick_hit / N_EVAL:.3f}")
    print(f"Place hit rate: {num_place_hit / N_EVAL:.3f}")
    print(f"Both hit rate: {num_both_hit / N_EVAL:.3f}")


if __name__ == "__main__":
    main()