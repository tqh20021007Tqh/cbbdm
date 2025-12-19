import torch
import torch.nn as nn
import torch.nn.functional as F

class HFFD(nn.Module):
    """HFFD：串行膨胀卷积+残差连接（修复残差通道匹配）"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 串行膨胀卷积（膨胀率递增：1→2→4，添加激活函数）
        self.dilated_convs = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=4, dilation=4),
        )
        # 修复：残差连接通道对齐（若输入输出通道不同，用1×1卷积映射）
        self.residual = nn.Conv2d(in_channels, out_channels, 1, bias=False) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        conv_out = self.dilated_convs(x)
        # 残差连接 + 激活（与ResBlock逻辑对齐）
        return F.relu(conv_out + self.residual(x), inplace=True)