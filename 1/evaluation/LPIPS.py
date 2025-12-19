import os
import torch
import lpips
from tqdm import tqdm


def calc_LPIPS(gen_dir, gt_dir, device='cuda:0'):
    """
    计算两个文件夹中一一对应图像的 LPIPS 距离。
    假设两个文件夹内的文件数量相同，且文件名列表按顺序对应。

    :param gen_dir: 生成图像文件夹路径
    :param gt_dir: 真实图像文件夹路径
    :param device: 计算设备
    :return: 平均 LPIPS 距离
    """
    # 确保输出目录存在
    os.makedirs('results', exist_ok=True)

    # 定义 LPIPS 模型
    loss_fn = lpips.LPIPS(net='alex').to(device)

    # 获取两个文件夹中的所有图像文件名，并排序
    # 排序很重要，它定义了图像的配对关系
    gen_filenames = sorted([f for f in os.listdir(gen_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    gt_filenames = sorted([f for f in os.listdir(gt_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    # 检查两个文件夹的文件数量是否一致
    if len(gen_filenames) != len(gt_filenames):
        raise ValueError(
            f"生成图像文件夹 ({len(gen_filenames)} 个文件) 和真实图像文件夹 ({len(gt_filenames)} 个文件) 中的文件数量不一致！")

    print(f"找到 {len(gen_filenames)} 对图像，开始计算 LPIPS...")

    total_distance = 0.0

    # 使用 tqdm 显示进度条
    for gen_name, gt_name in tqdm(zip(gen_filenames, gt_filenames), total=len(gen_filenames)):
        # 构建完整的文件路径
        gen_path = os.path.join(gen_dir, gen_name)
        gt_path = os.path.join(gt_dir, gt_name)

        # 加载并转换图像
        try:
            gen_img = lpips.im2tensor(lpips.load_image(gen_path)).to(device)
            gt_img = lpips.im2tensor(lpips.load_image(gt_path)).to(device)
        except Exception as e:
            print(f"\n警告: 无法加载图像对 ({gen_name}, {gt_name})。错误: {e}")
            continue

        # 计算 LPIPS 距离
        distance = loss_fn(gen_img, gt_img).item()
        total_distance += distance

    # 计算平均距离
    avg_distance = total_distance / len(gen_filenames) if len(gen_filenames) > 0 else 0

    print(f"\n计算完成！")
    print(f"平均 LPIPS 距离: {avg_distance:.4f}")

    # 将结果保存到文件
    with open(os.path.join('results', 'lpips_results.txt'), 'w') as f:
        f.write(f"Average LPIPS Distance: {avg_distance:.4f}\n")

    return avg_distance


# --- 主程序入口 ---
if __name__ == "__main__":
    # --- 请在这里修改你的路径 ---
    # 生成图像所在的文件夹'/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face_lbbdm/LBBDM-f4/sample_to_eval/200'
    # GENERATED_IMAGE_DIR = '/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face/LBBDM-Skull2Face/sample_to_eval/200'
    # # 真实图像所在的文件夹
    # GROUND_TRUTH_DIR = '/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face/LBBDM-Skull2Face/sample_to_eval/ground_truth'

    GENERATED_IMAGE_DIR = '/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face_lbbdm/LBBDM-f4/sample_to_eval/200'
    # 真实图像所在的文件夹
    GROUND_TRUTH_DIR = '/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face_lbbdm/LBBDM-f4/sample_to_eval/ground_truth'

    # 调用函数计算 LPIPS
    calc_LPIPS(gen_dir=GENERATED_IMAGE_DIR, gt_dir=GROUND_TRUTH_DIR)