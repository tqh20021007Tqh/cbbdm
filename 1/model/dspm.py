import torch
import torch.nn as nn
import torch.nn.functional as F


class DSPM(nn.Module):
    """中层ResBlock替换为DSPM：双分支卷积+串行注意力（修复时间步嵌入）"""

    def __init__(self, in_channels, out_channels, time_emb_dim=None):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        # 双分支卷积：标准卷积 + 多速率膨胀卷积
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=2, dilation=2),  # 膨胀率2
            nn.ReLU(inplace=True)
        )
        # 串行注意力：通道注意力 + 空间注意力
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels * 2, out_channels, 1),
            nn.Sigmoid()
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(out_channels, 1, 3, padding=1),
            nn.Sigmoid()
        )
        # 1×1卷积降维（匹配输出通道）
        self.reduce_conv = nn.Conv2d(out_channels, out_channels, 1)
        # 时间步嵌入（与ResBlock对齐）
        self.time_emb = nn.Linear(time_emb_dim, out_channels) if time_emb_dim else None

    def forward(self, x, time_emb=None):
        # 双分支特征提取
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        concat_feat = torch.cat([b1, b2], dim=1)  # 双分支拼接

        # 通道注意力
        channel_mask = self.channel_attn(concat_feat)
        feat = b1 * channel_mask + b2 * (1 - channel_mask)

        # 空间注意力
        spatial_mask = self.spatial_attn(feat)
        feat = feat * spatial_mask

        # 降维
        feat = self.reduce_conv(feat)

        # 时间步嵌入（与ResBlock逻辑对齐）
        if self.time_emb and time_emb is not None:
            time_emb_feat = self.time_emb(F.silu(time_emb))[:, :, None, None]
            feat += time_emb_feat

        return F.relu(feat, inplace=True)  # 与ResBlock激活函数对齐