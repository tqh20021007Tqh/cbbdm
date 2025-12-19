import torch
import torch.nn as nn
import torch.nn.functional as F

class HFFE(nn.Module):
    """HFFE：掩码加权+坐标注意力（修复尺寸对齐）"""
    def __init__(self, in_channels):
        super().__init__()
        # 双掩码加权（匹配输入通道）
        self.mask_mlp = nn.Sequential(
            nn.Conv2d(in_channels*2, in_channels, 1),
            nn.Sigmoid()
        )
        # 坐标注意力（强化空间对齐）
        self.coord_attn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, low_feat, high_feat):
        # 修复：强制上采样后尺寸与low_feat完全一致
        high_feat_up = F.interpolate(
            high_feat,
            size=low_feat.shape[2:],  # 匹配低层特征尺寸
            mode='bilinear',
            align_corners=False
        )
        # 双掩码加权
        mask = self.mask_mlp(torch.cat([low_feat, high_feat_up], dim=1))
        fused = low_feat * mask + high_feat_up * (1 - mask)
        # 坐标注意力对齐空间位置
        fused = fused * self.coord_attn(fused)
        return fused