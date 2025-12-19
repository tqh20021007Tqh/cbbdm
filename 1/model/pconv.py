import torch
import torch.nn as nn
import torch.nn.functional as F


class PConv(nn.Module):
    """风车形卷积（修复通道数整除问题 + 激活函数对齐）"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        # 修复：确保4个分支的总通道数=out_channels（处理out_channels不能被4整除的情况）
        branch_out = out_channels // 4
        self.branch1 = nn.Conv2d(in_channels, branch_out, kernel_size, stride, padding)
        self.branch2 = nn.Conv2d(in_channels, branch_out, kernel_size, stride, padding)
        self.branch3 = nn.Conv2d(in_channels, branch_out, kernel_size, stride, padding)
        # 剩余通道分配给第4个分支
        self.branch4 = nn.Conv2d(in_channels, out_channels - 3 * branch_out, kernel_size, stride, padding)

        # 融合卷积 + BatchNorm（匹配原ResBlock的激活逻辑）
        self.fusion_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        concat_feat = torch.cat([b1, b2, b3, b4], dim=1)  # 通道拼接
        out = self.fusion_conv(concat_feat)
        out = self.bn(out)
        return F.relu(out, inplace=True)  # 与原ResBlock的激活函数对齐