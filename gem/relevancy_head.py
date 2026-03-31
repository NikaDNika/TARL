import torch
import torch.nn as nn

class RelevancyHead(nn.Module):
    """小型 CNN，把 CLIP 相关性 + 图像特征 refine 成新的相关性图。

    输入:
        clip_map: [B, 1, H', W']    # padded 后的文本相关性图
        img:      [B, C, H', W']    # padded 后的 RGBD (C=6)

    输出:
        logits:   [B, 1, H', W']    # 未过 sigmoid 的相关性 logits
    """
    def __init__(self, in_channels_clip=1, in_channels_img=6, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels_clip + in_channels_img, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, 1),
        )

    def forward(self, clip_map, img):
        x = torch.cat([clip_map, img], dim=1)
        logits = self.net(x)
        return logits