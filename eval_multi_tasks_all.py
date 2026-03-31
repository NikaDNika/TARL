#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Offline evaluation of a multi-task TARL/TVRM model on all tasks in a group.

For each task in RavensMultiTaskDataset.MULTI_TASKS[GROUP_NAME]["test"]:
  - If dataset {task}-{split} exists:
      - Build a single-task RavensDataset on {task}-{split}.
      - For N_EVAL samples:
          - Run pick/place forward once (no augmentation).
          - Argmax over SE(2) grid to get predicted pick/place.
          - Compare to ground-truth pixels (忽略角度).
      - Compute pick_hit / place_hit / both_hit for that task.
  - Else: skip this task with a warning.

Finally, print per-task hit rates and macro-averaged hit rates across evaluated tasks.
"""

import os
import numpy as np
import torch
from omegaconf import OmegaConf

from cliport.dataset import RavensDataset, RavensMultiTaskDataset
from gem.gem_lang_goal import GEMAgent
from gem.parser import parse_instruction


# ----------------- 根据你的实验配置修改这里 -----------------
EXP_DIR = "/home/wuyou/GEM_code/gem_multi_seed0/multi-language-conditioned-n-train100/GEM-unetl-score-vit-postLinearMul-3-unetl-eunet-ParTrue-TopdownFalse-CropTrue-Ratio0.2-Vlmnormal-augTrue"
CKPT_PATH = os.path.join(
    EXP_DIR,
    "checkpoints",
    "steps=600000.pt",
)

DATA_ROOT = "/home/wuyou/GEM_code/data/gem_sim"
DATA_DIR = os.path.join(DATA_ROOT, "data")

GROUP_NAME = "multi-language-conditioned"
SPLIT = "test"            # 只测试不验证
N_EVAL_PER_TASK = 1000    # 每个任务采样多少个样本

PIXEL_TOL = 8             # 像素容差
ANGLE_TOL = np.pi         # 这里设为 pi，相当于不看角度
# --------------------------------------------------------------


def load_cfg_for_agent(exp_dir: str) -> OmegaConf:
    cfg_path = os.path.join(exp_dir, "config.yaml")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"[Eval] Config not found: {cfg_path}")
    cfg = OmegaConf.load(cfg_path)
    return cfg


def build_agent(cfg_agent: OmegaConf) -> GEMAgent:
    name = f"{cfg_agent['train']['task']}-GEM-{cfg_agent['train']['n_demos']}"
    agent = GEMAgent(name, cfg_agent, train_ds=None, test_ds=None)
    device = agent.device_type
    agent.load(CKPT_PATH)
    agent.to(device)
    agent.eval()
    print(f"[Eval] Loaded agent from: {CKPT_PATH}")
    return agent


def build_single_task_dataset(cfg_agent: OmegaConf, task_name: str, split: str):
    """构造单任务 RavensDataset；若数据集不存在则返回 None 并打印 warning."""
    cfg_ds = OmegaConf.create(OmegaConf.to_container(cfg_agent, resolve=True))
    cfg_ds["task"] = task_name
    cfg_ds["train"]["task"] = task_name
    if "type" in cfg_ds["dataset"]:
        cfg_ds["dataset"]["type"] = "simulation"

    path = os.path.join(DATA_DIR, f"{task_name}-{split}")
    if not os.path.exists(path):
        print(f"[Eval] WARNING: dataset path not found for task {task_name}: {path}. Skip this task.")
        return None

    ds = RavensDataset(path, cfg_ds, n_demos=0, augment=False)
    print(f"[Eval]   Loaded dataset: {path}, n_episodes={ds.n_episodes}")
    return ds


def se2_argmax_pick(pick_conf: np.ndarray):
    argmax = np.argmax(pick_conf)
    H, W, R = pick_conf.shape
    y, x, r = np.unravel_index(argmax, (H, W, R))
    theta = r * (2 * np.pi / R)
    return (y, x, theta)


def se2_argmax_place(place_conf: np.ndarray):
    argmax = np.argmax(place_conf)
    H, W, R = place_conf.shape
    y, x, r = np.unravel_index(argmax, (H, W, R))
    theta = r * (2 * np.pi / R)
    return (y, x, theta)


def eval_once(agent: GEMAgent, sample: dict, task_name: str):
    """对单个 sample 做一次推理，返回 pick/place 是否在 PIXEL_TOL 内命中（忽略角度）."""
    img = sample["img"]                     # [H,W,6]
    clip_features = sample["clip_features"] # [H,W,C]
    lang_goal = sample["lang_goal"]
    p0_gt = sample["p0"]                    # [y,x]
    p1_gt = sample["p1"]

    clip_pick = np.repeat(clip_features, 3, axis=-1)
    clip_place = np.repeat(clip_features, 3, axis=-1)

    p0_lan, p1_lan = parse_instruction(task_name, lang_goal)

    with torch.no_grad():
        pick_conf = agent.attention.forward(
            img, clip_pick, p0_lan, softmax=True
        )  # [H,W,R]
    p0_pred_y, p0_pred_x, _ = se2_argmax_pick(pick_conf)

    with torch.no_grad():
        place_conf = agent.transport.forward(
            img, clip_place, p1_lan, (p0_pred_y, p0_pred_x), softmax=True
        )  # [H,W,R]
    p1_pred_y, p1_pred_x, _ = se2_argmax_place(place_conf)

    p0_err = np.linalg.norm(np.array(p0_gt) - np.array([p0_pred_y, p0_pred_x]))
    p1_err = np.linalg.norm(np.array(p1_gt) - np.array([p1_pred_y, p1_pred_x]))

    pick_hit = (p0_err <= PIXEL_TOL)
    place_hit = (p1_err <= PIXEL_TOL)
    return pick_hit, place_hit


def main():
    print("========== Multi-task offline eval on ALL tasks ==========")
    print(f"[Eval] EXP_DIR   = {EXP_DIR}")
    print(f"[Eval] CKPT_PATH = {CKPT_PATH}")
    print(f"[Eval] GROUP     = {GROUP_NAME}, SPLIT = {SPLIT}")
    print(f"[Eval] N_EVAL_PER_TASK = {N_EVAL_PER_TASK}")
    print(f"[Eval] PIXEL_TOL = {PIXEL_TOL}, ANGLE_TOL = {ANGLE_TOL} (angle ignored)")

    cfg_agent = load_cfg_for_agent(EXP_DIR)
    agent = build_agent(cfg_agent)

    if GROUP_NAME not in RavensMultiTaskDataset.MULTI_TASKS:
        raise KeyError(f"[Eval] GROUP_NAME '{GROUP_NAME}' not found in RavensMultiTaskDataset.MULTI_TASKS")
    TASK_LIST = RavensMultiTaskDataset.MULTI_TASKS[GROUP_NAME][SPLIT]
    print(f"[Eval] Tasks in group '{GROUP_NAME}' ({SPLIT} split):")
    for t in TASK_LIST:
        print("  -", t)

    all_results = {}  # {task_name: {"pick":..., "place":..., "both":...}}

    for task_name in TASK_LIST:
        print("\n------------------------------")
        print(f"[Eval] Task = {task_name}-{SPLIT}")
        ds = build_single_task_dataset(cfg_agent, task_name, SPLIT)
        if ds is None:
            # 数据集不存在，直接跳过
            continue

        num_pick_hit = 0
        num_place_hit = 0
        num_both_hit = 0

        for i in range(N_EVAL_PER_TASK):
            sample = ds.get_sample()
            pick_hit, place_hit = eval_once(agent, sample, task_name)

            if pick_hit:
                num_pick_hit += 1
            if place_hit:
                num_place_hit += 1
            if pick_hit and place_hit:
                num_both_hit += 1

            if (i + 1) % 200 == 0:
                print(f"[{i+1}/{N_EVAL_PER_TASK}] "
                      f"pick_hit={num_pick_hit/(i+1):.3f}, "
                      f"place_hit={num_place_hit/(i+1):.3f}, "
                      f"both_hit={num_both_hit/(i+1):.3f}")

        pick_rate = num_pick_hit / N_EVAL_PER_TASK
        place_rate = num_place_hit / N_EVAL_PER_TASK
        both_rate = num_both_hit / N_EVAL_PER_TASK

        print(f"[Task Summary] {task_name}-{SPLIT}: "
              f"pick={pick_rate:.3f}, place={place_rate:.3f}, both={both_rate:.3f}")

        all_results[task_name] = {
            "pick": pick_rate,
            "place": place_rate,
            "both": both_rate,
        }

    # 计算所有“实际评估到的任务”的宏平均
    if not all_results:
        print("[Eval] WARNING: no tasks were evaluated (all datasets missing?).")
        return

    all_pick = [v["pick"] for v in all_results.values()]
    all_place = [v["place"] for v in all_results.values()]
    all_both = [v["both"] for v in all_results.values()]

    avg_pick = float(np.mean(all_pick))
    avg_place = float(np.mean(all_place))
    avg_both = float(np.mean(all_both))

    print("\n========== Overall Summary ==========")
    for t, v in all_results.items():
        print(f"{t:35s}  pick={v['pick']:.3f}, place={v['place']:.3f}, both={v['both']:.3f}")
    print("-------------------------------------")
    print(f"Macro-avg over {len(all_results)} evaluated tasks:")
    print(f"  pick_hit  = {avg_pick:.3f}")
    print(f"  place_hit = {avg_place:.3f}")
    print(f"  both_hit  = {avg_both:.3f}")


if __name__ == "__main__":
    main()