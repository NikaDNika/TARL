# gem/extract_diffusion_dataset.py

import os
import numpy as np
import torch
import hydra
from pathlib import Path

from cliport.dataset import RavensDataset
from gem.clip_preprocess import CLIP_processor


def pack_action(frame, H, W):
    """把 p0/p1 + theta 打成 6 维归一化动作向量。"""
    p0 = frame['p0']         # (u0, v0)
    p1 = frame['p1']         # (u1, v1)
    p0_theta = frame['p0_theta']
    p1_theta = frame['p1_theta']

    u0 = p0[0] / H
    v0 = p0[1] / W
    u1 = p1[0] / H
    v1 = p1[1] / W
    theta0 = p0_theta / (2 * np.pi)   # 大致归一化到 [-1,1]
    theta1 = p1_theta / (2 * np.pi)

    return np.array([u0, v0, theta0, u1, v1, theta1], dtype=np.float32)


@hydra.main(config_path="../cliport/cfg", config_name="train")
def main(cfg):
    """
    用 RavensDataset + CLIP 抽取 (embedding, action) 数据集，存成 diffusion_dataset.npz。

    embedding 定义：GAP(clip_features) + CLIP(lang_goal)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data_dir = cfg['train']['data_dir']
    task = cfg['train']['task']
    n_demos = cfg['train']['n_demos']
    dataset_path = os.path.join(data_dir, f"{task}-train")

    print(f"Loading RavensDataset from {dataset_path}")
    train_ds = RavensDataset(dataset_path, cfg, n_demos=n_demos, augment=False)

    # 初始化 CLIP 文本编码器（和 GEM 里用的是同一个封装）
    clip_type = cfg['dataset']['clip_type']  # 一般是 'normal'
    vlm_model = CLIP_processor(clip_type)
    print(f"Use CLIP_processor with clip_type={clip_type}")

    # 抽样数量，可以用 n_demos * 若干倍（每个 demo 多抽几步）
    n_samples = cfg['gem'].get('diffusion_n_samples', n_demos * 20)
    print(f"Extracting {n_samples} samples for diffusion dataset")

    all_embs = []
    all_acts = []

    with torch.no_grad():
        for i in range(n_samples):
            frame = train_ds.get_sample()  # 随机抽一个 step

            img = frame['img']                  # [H,W,C_img]
            clip_feat = frame['clip_features']  # [Hc,Wc,Cc]
            lang_goal = frame['lang_goal']

            H, W = img.shape[0], img.shape[1]

            # 1) 视觉 embedding：对 clip_features 做 GAP
            if clip_feat.ndim != 3:
                raise ValueError(f"Unexpected clip_features shape: {clip_feat.shape}")
            feat_t = torch.from_numpy(clip_feat).float().permute(2, 0, 1).unsqueeze(0).to(device)
            vis_emb = feat_t.mean(dim=[2, 3]).squeeze(0)    # [Cc]

            # 2) 文本 embedding：CLIP(lang_goal)
            text_emb = vlm_model.get_clip_text_feature(lang_goal)
            if isinstance(text_emb, np.ndarray):
                text_emb = torch.from_numpy(text_emb).float().to(device)
            else:
                text_emb = text_emb.to(device)

            # 压成一维向量 [D_text]
            if text_emb.ndim > 1:
                text_emb = text_emb.squeeze(0)

            emb = torch.cat([vis_emb, text_emb], dim=-1)    # [D]
            all_embs.append(emb.cpu().numpy())

            # 3) 打包动作
            act = pack_action(frame, H, W)                  # [6]
            all_acts.append(act)

            if (i + 1) % 100 == 0:
                print(f"{i+1}/{n_samples} samples done")

    all_embs = np.stack(all_embs, axis=0)  # [N, D]
    all_acts = np.stack(all_acts, axis=0)  # [N, 6]

    # 保存到当前 experiment 的 log_dir
    out_dir = Path(cfg['train']['log_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "diffusion_dataset.npz"
    np.savez_compressed(out_path, embs=all_embs, acts=all_acts)
    print(f"Saved diffusion dataset to {out_path}")


if __name__ == "__main__":
    main()