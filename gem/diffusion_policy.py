# gem/diffusion_policy.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


# ---------- 时间步 embedding ----------

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.fc = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t):
        # t: [B] int64
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return self.fc(emb)


# ---------- 条件 encoder：视觉 + 语言 ----------

class ObsEncoder(nn.Module):
    """
    把 img + (可选) clip_feature + 语言向量 -> cond embedding
    """
    def __init__(self, img_ch, lang_dim, cond_dim=256):
        super().__init__()
        mid = 32
        self.conv = nn.Sequential(
            nn.Conv2d(img_ch, mid, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Linear(mid + lang_dim, cond_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, img, lang_emb):
        """
        img: [B, C, H, W]
        lang_emb: [B, D_lang]
        """
        h = self.conv(img)                       # [B, mid, H', W']
        h = h.mean(dim=[2, 3])                   # GAP -> [B, mid]
        x = torch.cat([h, lang_emb], dim=-1)     # [B, mid + D_lang]
        return self.fc(x)                        # [B, cond_dim]


# ---------- 动作噪声预测网络（MLP-UNet 风格） ----------

class ActionDiffusionModel(nn.Module):
    """
    epsilon_theta(x_t, t, c)
    x_t: [B, act_dim]
    t: [B] int
    c: [B, cond_dim]
    """
    def __init__(self, act_dim, cond_dim, time_dim=128, hidden_dim=256):
        super().__init__()
        self.time_mlp = TimeEmbedding(time_dim)

        self.fc1 = nn.Linear(act_dim, hidden_dim)
        self.fc_time = nn.Linear(time_dim, hidden_dim)
        self.fc_cond = nn.Linear(cond_dim, hidden_dim)

        self.net = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, act_dim),
        )

    def forward(self, x, t, cond):
        """
        x: [B, act_dim]
        t: [B] (int)
        cond: [B, cond_dim]
        """
        t_emb = self.time_mlp(t)            # [B, time_dim]
        h_x = self.fc1(x)
        h_t = self.fc_time(t_emb)
        h_c = self.fc_cond(cond)

        h = h_x + h_t + h_c                # broadcast add
        out = self.net(h)
        return out


# ---------- Gaussian Diffusion wrapper ----------

class GaussianDiffusionPolicy(nn.Module):
    def __init__(self,
                 act_dim,
                 img_ch,
                 lang_dim,
                 cond_dim=256,
                 n_steps=50,
                 beta_start=1e-4,
                 beta_end=0.02,
                 device='cuda'):
        super().__init__()

        self.n_steps = n_steps

        # 先保存 device
        self.device = torch.device(device)

        # 噪声 schedule 放在目标 device 上
        betas = torch.linspace(beta_start, beta_end, n_steps, device=self.device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1 - alphas_cumprod))

        # 子网络（先建在默认 device 上）
        self.obs_encoder = ObsEncoder(img_ch, lang_dim, cond_dim)
        self.model = ActionDiffusionModel(act_dim, cond_dim)

        # 关键：把整个模块（参数 + buffer）搬到目标 device
        self.to(self.device)


    def q_sample(self, x0, t, noise):
        """
        前向扩散：x_t = sqrt(a_bar_t)*x0 + sqrt(1-a_bar_t)*noise
        x0: [B, act_dim]
        t: [B] int
        noise: [B, act_dim]
        """
        sqrt_ab = self.sqrt_alphas_cumprod[t].unsqueeze(-1)          # [B,1]
        sqrt_om = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        return sqrt_ab * x0 + sqrt_om * noise

    def p_losses(self, x0, img, lang_emb):
        """
        单步 loss：采样 t, epsilon，训练 epsilon_theta 逼近 epsilon
        x0: [B, act_dim]
        img: [B, C, H, W]
        lang_emb: [B, D_lang]
        """
        B = x0.size(0)
        device = x0.device
        t = torch.randint(0, self.n_steps, (B,), device=device, dtype=torch.long)
        noise = torch.randn_like(x0)

        # 条件
        cond = self.obs_encoder(img, lang_emb)   # [B, cond_dim]

        x_t = self.q_sample(x0, t, noise)
        pred_noise = self.model(x_t, t, cond)

        loss = F.mse_loss(pred_noise, noise)
        return loss

    @torch.no_grad()
    def p_sample_loop(self, img, lang_emb, shape):
        """
        反向采样：从标准高斯开始一步步反推
        shape: (B, act_dim)
        """
        B, act_dim = shape
        device = self.device
        x_t = torch.randn(B, act_dim, device=device)

        cond = self.obs_encoder(img, lang_emb)

        for step in reversed(range(self.n_steps)):
            t = torch.full((B,), step, device=device, dtype=torch.long)
            beta_t = self.betas[t].unsqueeze(-1)
            alpha_t = self.alphas[t].unsqueeze(-1)
            alpha_bar_t = self.alphas_cumprod[t].unsqueeze(-1)

            eps_theta = self.model(x_t, t, cond)

            # DDPM 更新公式
            if step > 0:
                noise = torch.randn_like(x_t)
            else:
                noise = torch.zeros_like(x_t)

            x_t = (1.0 / torch.sqrt(alpha_t)) * (
                    x_t - (beta_t / torch.sqrt(1 - alpha_bar_t)) * eps_theta
                ) + torch.sqrt(beta_t) * noise

        return x_t


    # ========== 公共接口：训练一步 / 采样 ==========

    def train_step(self, optimizer, x0, img, lang_emb):
        """
        x0: [B, act_dim]  (标准化后的 GT 动作)
        img: [B, C, H, W]
        lang_emb: [B, D_lang]
        """
        self.train()
        optimizer.zero_grad()
        loss = self.p_losses(x0, img, lang_emb)
        loss.backward()
        optimizer.step()
        return loss

    @torch.no_grad()
    def sample_action(self, img, lang_emb, act_dim):
        """
        从扩散模型采样一个动作向量
        img: [1, C, H, W]
        lang_emb: [1, D_lang]
        """
        self.eval()
        x0 = self.p_sample_loop(img, lang_emb, (img.size(0), act_dim))
        return x0