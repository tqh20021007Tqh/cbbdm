import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint  # 梯度检查点依赖
from .pconv import PConv
from .dspm import DSPM
from .hffe import HFFE
from .hffd import HFFD


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim=None, is_bottom=False, is_mid=False):
        super().__init__()
        self.time_emb = nn.Linear(time_emb_dim, out_channels) if time_emb_dim else None
        self.is_bottom = is_bottom
        self.is_mid = is_mid

        # 底层→PConv；中层→DSPM；上层→原卷积
        if is_bottom:
            self.conv_block = PConv(in_channels, out_channels)
        elif is_mid:
            self.conv_block = DSPM(in_channels, out_channels, time_emb_dim)
        else:
            self.conv_block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
            )

        # 尺寸兼容性：shortcut自适应池化（修复尺寸对齐逻辑）
        self.shortcut = nn.Sequential(
            nn.AdaptiveAvgPool2d(output_size=None),  # 自动匹配输入尺寸
            nn.Conv2d(in_channels, out_channels, 1, bias=False) if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x, time_emb=None):
        # 修复PConv/DSPM的forward调用逻辑（区分是否接收time_emb）
        if self.is_mid:  # DSPM需要time_emb
            h = self.conv_block(x, time_emb)
        else:  # PConv/普通卷积不需要time_emb
            h = self.conv_block(x)

        # 时间步嵌入（匹配原UNetModel的silu激活）
        if self.time_emb and time_emb is not None:
            time_emb_feat = self.time_emb(F.silu(time_emb))[:, :, None, None]
            h += time_emb_feat

        # 残差连接 + 激活
        h += self.shortcut(x)
        return F.relu(h, inplace=True)


# 核心修改：类名改为UNetModel（匹配原项目），入参完全对齐原UNetModel
class UNetModel(nn.Module):
    def __init__(self, image_size, in_channels, model_channels, out_channels, num_res_blocks,
                 attention_resolutions, channel_mult, conv_resample=True, dims=2, num_heads=8,
                 num_head_channels=64, use_scale_shift_norm=True, resblock_updown=True,
                 use_spatial_transformer=False, context_dim=None, condition_key="nocond"):
        super().__init__()
        # 硬编码PConv/DSPM替换参数（替代配置文件传入）
        self.pconv_bottom_channels = 128  # 底层PConv通道阈值
        self.dspm_mid_layers = [1]  # 中层DSPM对应的层数（channel_mult=4的层）
        self.num_layers = len(channel_mult)  # 从channel_mult获取层数

        # 时间步嵌入层（匹配原UNetModel维度：model_channels*4）
        self.time_emb_dim = model_channels * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(model_channels, self.time_emb_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.time_emb_dim, self.time_emb_dim)
        )

        # 编码器层：区分底层（is_bottom）、中层（is_mid）
        self.downs = nn.ModuleList()
        prev_ch = in_channels
        for i in range(self.num_layers):
            curr_ch = model_channels * channel_mult[i]
            # 硬编码替换条件：底层（≤128）用PConv，中层（指定层）用DSPM
            is_bottom = (i == 0) and (curr_ch <= self.pconv_bottom_channels)
            is_mid = i in self.dspm_mid_layers

            self.downs.append(
                ResBlock(
                    in_channels=prev_ch,
                    out_channels=curr_ch,
                    time_emb_dim=self.time_emb_dim,
                    is_bottom=is_bottom,
                    is_mid=is_mid
                )
            )
            prev_ch = curr_ch

        # 瓶颈层（UNet核心结构）
        self.bottleneck = ResBlock(
            in_channels=prev_ch,
            out_channels=prev_ch * 2,
            time_emb_dim=self.time_emb_dim
        )

        # 解码器层：替换为HFFD，跳跃连接替换为HFFE
        self.ups = nn.ModuleList()
        prev_ch = prev_ch * 2
        for i in range(self.num_layers):
            curr_ch = model_channels * channel_mult[self.num_layers - 1 - i]
            # 解码器结构：上采样 → HFFE → HFFD
            self.ups.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False))
            self.ups.append(HFFE(in_channels=curr_ch))  # HFFE跳跃连接
            self.ups.append(HFFD(in_channels=prev_ch + curr_ch, out_channels=curr_ch))  # 拼接后通道数修正
            prev_ch = curr_ch

        # 输出层（映射到输出通道）
        self.out_conv = nn.Conv2d(prev_ch, out_channels, kernel_size=1, padding=0)

    def forward(self, x, time_emb):
        # 时间步嵌入编码（匹配原UNetModel逻辑）
        time_emb = self.time_mlp(time_emb)
        skips = []

        # 编码器前向（PConv/DSPM层启用梯度检查点）
        for down in self.downs:
            if down.is_bottom or down.is_mid:
                # 核心修改：移除use_reentrant=False（兼容PyTorch<2.0）
                x = checkpoint.checkpoint(down, x, time_emb)
            else:
                x = down(x, time_emb)
            skips.append(x)
            x = nn.MaxPool2d(2)(x)

        # 瓶颈层前向
        x = self.bottleneck(x, time_emb)

        # 解码器前向（修复索引逻辑）
        for i in range(0, len(self.ups), 3):
            up = self.ups[i]
            hffe = self.ups[i + 1]
            hffd = self.ups[i + 2]

            x = up(x)
            skip = skips.pop()

            # 强制尺寸对齐：确保上采样后x与skip尺寸一致
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)

            # HFFE融合跳跃连接（替换传统拼接）
            x = hffe(low_feat=skip, high_feat=x)
            # HFFD解码（启用梯度检查点，移除use_reentrant）
            x = checkpoint.checkpoint(hffd, x)

        # 输出层
        x = self.out_conv(x)
        return x

