import torch
import torchvision
import torchvision.transforms as transforms
from pytorch_fid import fid_score


def calc_FID(input_path1, input_path2, batch_size=1, device=None, dims=2048):
    """
    计算两个图像目录之间的FID分数
    Args:
        input_path1: 第一个图像目录路径（通常是生成的图像）
        input_path2: 第二个图像目录路径（通常是真实图像/ground truth）
        batch_size: 批次大小（根据显存调整）
        device: 运行设备（默认自动检测GPU，没有则用CPU）
        dims: Inception-v3模型的特征维度（默认2048，可选768/192/64）
    Returns:
        fid_value: 计算得到的FID分数（数值越小，图像质量越接近）
    """
    # 自动检测设备（优先GPU）
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # 计算FID分数
    fid_value = fid_score.calculate_fid_given_paths(
        paths=[input_path1, input_path2],
        batch_size=batch_size,
        device=device,
        dims=dims,
        num_workers=1  # 减少线程数，避免多进程冲突
    )

    print(f'FID value between {input_path1} and {input_path2}: {fid_value:.4f}')
    return fid_value


# 关键修改：将直接执行的代码放到这个判断块中
if __name__ == "__main__":
    # 仅当直接运行 FID.py 时，才执行以下评估（测试用）
    # 可选：根据需要注释/取消注释对应的测试路径
    # 测试路径1
    # calc_FID(
    #     input_path1='/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face/LBBDM-Skull2Face/sample_to_eval/200',
    #     input_path2='/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face/LBBDM-Skull2Face/sample_to_eval/ground_truth'
    # )

    # 测试路径2（当前需要的路径）
    calc_FID(
        input_path1='/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face_lbbdm/LBBDM-f4/sample_to_eval/200',
        input_path2='/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face_lbbdm/LBBDM-f4/sample_to_eval/ground_truth'
    )