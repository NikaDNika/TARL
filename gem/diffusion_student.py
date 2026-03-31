# gem/diffusion_student.py

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import math
from pathlib import Path


# ---------- Dataset ----------

class EmbeddingActionDataset(Dataset):
    def __init__(self, npz_path):
        data = np.load(npz_path)
        self.embs = data['embs'].astype(np.float32)   # [N, D]
        self.acts = data['acts'].astype(np.float32)   # [N, 6]

    def __len__(self):
        return self.embs.shape[0]

    def __getitem__(self, idx):
        return self.embs[idx], self.acts[idx]


# ---------- Time embedding ----------

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t):
        # t: [B], int64
        half_dim = self.fc[0].in_features // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return self.fc(emb)


# ---------- 动作噪声预测模型：MLP ----------

class ActionDiffusionModel(nn.Module):
    def __init__(self, act_dim, cond_dim, time_dim=128, hidden_dim=256):
        super().__init__()
        self.time_mlp = TimeEmbedding(time_dim)

        self.fc_x = nn.Linear(act_dim, hidden_dim)
        self.fc_t = nn.Linear(time_dim, hidden_dim)
        self.fc_c = nn.Linear(cond_dim, hidden_dim)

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
        t: [B] int
        cond: [B, cond_dim]
        """
        t_emb = self.time_mlp(t)
        h = self.fc_x(x) + self.fc_t(t_emb) + self.fc_c(cond)
        return self.net(h)


# ---------- 一维 Gaussian Diffusion ----------

class GaussianDiffusion1D(nn.Module):
    def __init__(self, act_dim, cond_dim, n_steps=50,
                 beta_start=1e-4, beta_end=0.02, device='cuda'):
        super().__init__()
        self.n_steps = n_steps
        self.device = torch.device(device)

        betas = torch.linspace(beta_start, beta_end, n_steps, device=self.device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1 - alphas_cumprod))

        self.model = ActionDiffusionModel(act_dim, cond_dim).to(self.device)

    def q_sample(self, x0, t, noise):
        sqrt_ab = self.sqrt_alphas_cumprod[t].unsqueeze(-1)
        sqrt_om = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        return sqrt_ab * x0 + sqrt_om * noise

    def p_losses(self, x0, cond):
        """
        x0: [B, act_dim]  GT 动作向量
        cond: [B, cond_dim]  embedding
        """
        B = x0.size(0)
        device = x0.device
        t = torch.randint(0, self.n_steps, (B,), device=device, dtype=torch.long)
        noise = torch.randn_like(x0)

        x_t = self.q_sample(x0, t, noise)
        pred = self.model(x_t, t, cond)
        loss = F.mse_loss(pred, noise)
        return loss

    @torch.no_grad()
    def sample(self, cond, n_steps=None):
        """
        cond: [B, cond_dim]
        return: [B, act_dim]
        """
        if n_steps is None:
            n_steps = self.n_steps
        B, cond_dim = cond.shape
        act_dim = self.model.net[-1].out_features
        x_t = torch.randn(B, act_dim, device=self.device)

        for step in reversed(range(n_steps)):
            t = torch.full((B,), step, device=self.device, dtype=torch.long)
            beta_t = self.betas[t].unsqueeze(-1)
            alpha_t = self.alphas[t].unsqueeze(-1)
            alpha_bar_t = self.alphas_cumprod[t].unsqueeze(-1)

            eps_theta = self.model(x_t, t, cond)

            if step > 0:
                noise = torch.randn_like(x_t)
            else:
                noise = torch.zeros_like(x_t)

            x_t = (1.0 / torch.sqrt(alpha_t)) * (
                    x_t - (beta_t / torch.sqrt(1 - alpha_bar_t)) * eps_theta
                ) + torch.sqrt(beta_t) * noise

        return x_t


def train_diffusion(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset = EmbeddingActionDataset(args.dataset)
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=True, num_workers=4)

    N, emb_dim = dataset.embs.shape
    act_dim = dataset.acts.shape[1]
    print(f"Dataset size: {N}, emb_dim: {emb_dim}, act_dim: {act_dim}")

    model = GaussianDiffusion1D(act_dim=act_dim, cond_dim=emb_dim,
                                n_steps=args.diff_steps, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    global_step = 0
    for epoch in range(args.epochs):
        for embs, acts in loader:
            embs = embs.to(device)
            acts = acts.to(device)

            loss = model.p_losses(acts, embs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            global_step += 1
            if global_step % 100 == 0:
                print(f"Step {global_step} | Loss {loss.item():.4f}")

    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'state_dict': model.state_dict(),
        'emb_dim': emb_dim,
        'act_dim': act_dim,
        'n_steps': args.diff_steps,
    }, out_path)
    print(f"Saved diffusion student to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True,
                        help='Path to diffusion_dataset.npz')
    parser.add_argument('--out', type=str, required=True,
                        help='Path to save diffusion model .pt')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--diff_steps', type=int, default=50)
    args = parser.parse_args()
    train_diffusion(args)


if __name__ == '__main__':
    main()