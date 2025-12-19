import os

def fix_duplicate_png_suffix(folder_path):
    """修正文件夹中所有以 .png.png 结尾的文件名"""
    modified_count = 0  # 记录修改的文件数量
    # 遍历文件夹中的所有文件
    for filename in os.listdir(folder_path):
        # 只处理以 .png.png 结尾的文件
        if filename.endswith('.png.png'):
            old_path = os.path.join(folder_path, filename)
            # 确保是文件（不是文件夹）再修改
            if os.path.isfile(old_path):
                new_filename = filename[:-4]  # 移除末尾的 .png
                new_path = os.path.join(folder_path, new_filename)
                # 避免新文件名已存在导致冲突
                if not os.path.exists(new_path):
                    os.rename(old_path, new_path)
                    print(f"修改: {filename} -> {new_filename}")
                    modified_count += 1
                else:
                    print(f"跳过: {filename}，新文件名 {new_filename} 已存在")
    # 输出该文件夹的处理结果
    print(f"\n文件夹 {folder_path} 处理完成，共修改 {modified_count} 个文件\n")

# 要处理的文件夹列表（可添加多个）
folders_to_process = [
    r"/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face_lbbdm/LBBDM-f4/sample_to_eval/200",
    r"F:/cbbdm实验结果/2"
]

# 依次处理每个文件夹
for folder in folders_to_process:
    # 先检查文件夹是否存在
    if not os.path.exists(folder):
        print(f"警告：文件夹 {folder} 不存在，已跳过\n")
        continue
    fix_duplicate_png_suffix(folder)

print("所有文件夹处理完毕！")