#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Visualize textual, visual, and refined relevancy maps (Fig. 2 style).

From left to right:
1) input top-down RGB image,
2) textual relevancy R_text (from clip_topdown),
3) visual relevancy R_vis (from clip_topdown_crop),
4) refined relevancy R_ref produced by TARL (learnable relevancy head).
"""

import os
import numpy as np
import torch

# 先指定非 GUI 后端，避免 Qt 相关错误
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from omegaconf import OmegaConf

from cliport.dataset import RavensDataset
from gem.gem_lang_goal import GEMAgent


# ----------------- 手动填写这些路径 -----------------
# 1) 单任务 TARL 实验目录，里面应包含 checkpoints/ 和 config.yaml
EXP_DIR = "/home/wuyou/GEM_code/learnable_relevancy_seed0/put-block-in-bowl-unseen-colors-n-train100/GEM-unetl-score-vit-postLinearMul-3-unetl-eunet-ParTrue-TopdownFalse-CropTrue-Ratio0.2-Vlmnormal-augTrue"
# 2) 选一个 checkpoint
CKPT_PATH = os.path.join(
    EXP_DIR,
    "checkpoints",
    "steps=20000.pt",   # 如果你改了名字，这里对应改一下
)
# 3) 数据根目录（跟训练时的 train.data_root 一致）
DATA_ROOT = "/home/wuyou/GEM_code/data/gem_sim"
# 4) 任务名（比如 put-block-in-bowl-unseen-colors）
TASK_NAME = "put-block-in-bowl-unseen-colors"
# 5) 数据 split（train/val/test），这里用 train
SPLIT = "train"

# 6) 选一个 episode 和其中一个 step，可先用 0,0 测试
EPISODE_ID = 0
STEP_IDX = 0
# ----------------------------------------------------


def load_episode_and_sample(ds, episode_id, step_idx):
    """从数据集中读取原始 episode 和处理后的 sample（不做增强）."""
    episode, seed = ds.load(episode_id, images=True, cache=False)
    step_idx = min(step_idx, len(episode) - 1)
    datum = episode[step_idx]  # (obs, act, reward, info, clip, clip_topdown_crop)
    sample = ds.process_sample(datum, augment=False)
    return episode, datum, sample


def load_text_vis_maps(ds, episode_id, step_idx):
    """从 clip_topdown 和 clip_topdown_crop 中读取 R_text 和 R_vis."""
    action_path = os.path.join(ds._path, "action")
    fnames = sorted(os.listdir(action_path))
    if episode_id >= len(fnames):
        raise IndexError(f"episode_id {episode_id} out of range, only {len(fnames)} files.")
    fname = fnames[episode_id]

    # textual relevancy topdown: clip_topdown
    clip_topdown = ds._load_field(
        episode_id, "clip_topdown", fname, cache=False
    ) / 255.0
    # visual relevancy topdown: clip_topdown_crop
    clip_topdown_crop = ds._load_field(
        episode_id, "clip_topdown_crop", fname, cache=False
    ) / 255.0

    # 统一形状到 [T, H, W]
    if clip_topdown.ndim == 4:
        clip_topdown = clip_topdown[..., 0]
    if clip_topdown_crop.ndim == 4:
        clip_topdown_crop = clip_topdown_crop[..., 0]

    step_idx = min(step_idx, clip_topdown.shape[0] - 1)

    R_text = clip_topdown[step_idx]         # [H, W]
    R_vis = clip_topdown_crop[step_idx]     # [H, W]

    return R_text, R_vis


def compute_R_ref(agent, img, clip_features, lang):
    """利用 TARL 的 RelevancyHead 计算 refined relevancy R_ref."""
    attention = agent.attention
    device = attention.device
    padding = attention.padding  # [[pad_y],[pad_x],[0]]

    # ---- 1) 构造 padded 图像张量 ----
    in_img = img.copy()
    input_data = np.pad(in_img, padding, mode="constant")
    in_shape = (1,) + input_data.shape        # [1,H',W',6]
    input_data = input_data.reshape(in_shape).transpose(0, 3, 1, 2)  # [1,6,H',W']
    input_tensor = torch.from_numpy(input_data).to(torch.float32).to(device)

    # ---- 2) 构造 padded CLIP map (只取 pick 使用的通道) ----
    if attention.parse:
        clip_np = clip_features[..., 1:2]
    else:
        clip_np = clip_features[..., 0:1]     # [H,W,1]

    clip_np = np.pad(clip_np, padding, mode="constant").transpose(2, 0, 1)  # [1,H',W']
    input_clip_tensor = (
        torch.from_numpy(clip_np).to(torch.float32).unsqueeze(0).to(device)
    )  # [1,1,H',W']

    # ---- 3) 调用 RelevancyHead 得到 logits，并反去 padding ----
    if not (hasattr(attention, "relev_head") and attention.learn_relevancy):
        raise RuntimeError(
            "This checkpoint does not have a learnable relevancy head "
            "(gem.learn_relevancy=False). 请使用包含 Idea1 的 TARL 模型。"
        )

    attention.relev_head.eval()
    with torch.no_grad():
        refined_logits = attention.relev_head(input_clip_tensor, input_tensor)  # [1,1,H',W']
        gate = torch.sigmoid(refined_logits)  # [1,1,H',W']

    H, W = clip_features.shape[0], clip_features.shape[1]
    c0 = padding[:2, 0]  # [pad_top, pad_left]
    c1 = c0 + np.array([H, W])

    gate = gate[:, :, c0[0]:c1[0], c0[1]:c1[1]]  # [1,1,H,W]
    gate_np = gate.squeeze().cpu().numpy()       # [H,W]

    # ---- 4) 计算 R_ref = (0.5 + g) * R_clip ----
    R_clip = clip_features[..., 0]  # 取通道0 作为 CLIP relevancy 基图 [H,W]
    R_ref = (0.5 + gate_np) * R_clip

    return R_ref


def overlay_heatmap_on_rgb(rgb, heatmap, alpha=0.6, cmap_name="jet"):
    """将 heatmap 叠加到 RGB 上，返回 uint8 图像."""
    h = heatmap.astype(np.float32)
    h = (h - h.min()) / (h.max() - h.min() + 1e-6)  # 归一化到 0~1

    cmap = plt.get_cmap(cmap_name)(h)   # [H,W,4]
    cmap = (cmap[..., :3] * 255).astype(np.uint8)

    rgb_f = rgb.astype(np.float32)
    cmap_f = cmap.astype(np.float32)
    blended = (1 - alpha) * rgb_f + alpha * cmap_f
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return blended


def main():
    # 1) 读取 config 和构造 dataset
    cfg_path = os.path.join(EXP_DIR, "config.yaml")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")

    cfg = OmegaConf.load(cfg_path)
    # 保证 task 一致
    if "task" in cfg:
        cfg["task"] = TASK_NAME
    if "train" in cfg and "task" in cfg["train"]:
        cfg["train"]["task"] = TASK_NAME

    data_path = os.path.join(DATA_ROOT, "data", f"{TASK_NAME}-{SPLIT}")
    ds = RavensDataset(data_path, cfg, n_demos=0, augment=False)

    # 2) 读取 episode & sample
    episode, datum, sample = load_episode_and_sample(ds, EPISODE_ID, STEP_IDX)

    # 顶视 RGB
    img_topdown = sample["img"]         # [H,W,6]
    rgb = img_topdown[..., :3].astype(np.uint8)

    # 3) 读取 R_text, R_vis
    R_text, R_vis = load_text_vis_maps(ds, EPISODE_ID, STEP_IDX)

    # 4) 构造 agent & 载入 checkpoint，计算 R_ref
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = GEMAgent("VIS", cfg, train_ds=None, test_ds=None)
    agent.to(device)
    agent.load(CKPT_PATH)
    agent.eval()

    R_ref = compute_R_ref(
        agent,
        img_topdown,
        sample["clip_features"],  # [H,W,C]
        sample["lang_goal"],
    )

    # 5) 可视化
    img_Rtext = overlay_heatmap_on_rgb(rgb, R_text)
    img_Rvis = overlay_heatmap_on_rgb(rgb, R_vis)
    img_Rref = overlay_heatmap_on_rgb(rgb, R_ref)

    # 横向拼接
    fig_img = np.concatenate([rgb, img_Rtext, img_Rvis, img_Rref], axis=1)

    os.makedirs(EXP_DIR, exist_ok=True)
    out_path = os.path.join(EXP_DIR, "relevancy_example.png")
    plt.figure(figsize=(12, 3))
    plt.imshow(fig_img)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"[Done] Saved visualization to: {out_path}")


if __name__ == "__main__":
    main()