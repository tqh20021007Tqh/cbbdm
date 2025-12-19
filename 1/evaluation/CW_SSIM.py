import torch
# --- 添加兼容性代码 ---
if not hasattr(torch, 'rfft'):
    def rfft_compat(input, signal_ndim, onesided=True):
        # 这是一个简化的兼容性封装，可能需要根据实际需求调整
        # 假设 signal_ndim=2，这在图像处理中最常见
        assert signal_ndim == 2
        # 使用新的 torch.fft.fft 函数
        # dim=-signal_ndim 表示在最后 signal_ndim 个维度上进行FFT
        # norm='ortho' 是一个常见的选择，确保变换的正交性
        return torch.fft.fft(input, dim=(-signal_ndim, -1), norm='ortho')


    # 将兼容函数赋值给 torch.rfft
    torch.rfft = rfft_compat

import os
import sys  # 新增：导入sys模块
# 把当前文件夹加入Python路径（确保能找到SteerPyr相关文件）
sys.path.append('/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/evaluation/')

import torch
from PIL import Image
from tqdm import tqdm
import numpy as np
from torchvision import transforms
import torch.nn.functional as F

# 假设这两个文件与当前脚本在同一目录下，或者已添加到Python路径中
from utils import fspecial_gauss, prepare_image
from SteerPyrComplex import SteerablePyramid  # 保留一次导入即可
import math
class CW_SSIM(torch.nn.Module):
    '''
    This is an pytorch implementation of Complex-Wavelet
    Structural SIMilarity (CW-SSIM) index.

    M. P. Sampat, Z. Wang, S. Gupta, A. C. Bovik, M. K. Markey.
    "Complex Wavelet Structural Similarity: A New Image Similarity Index",
    IEEE Transactions on Image Processing, 18(11), 2385-401, 2009.

    Matlab version:
    https://www.mathworks.com/matlabcentral/fileexchange/43017-complex-wavelet-structural-similarity-index-cw-ssim
    '''
    def __init__(self, imgSize=[256,256], channels=3, level=4, ori=8, device = torch.device("cuda")):
        assert imgSize[0]==imgSize[1]
        super(CW_SSIM, self).__init__()
        self.device = device
        # print(f"\nInitializing CW-SSIM on device: {device}")
        self.ori = ori
        self.level = level
        self.channels = channels
        self.win7 = (torch.ones(channels,1,7,7)/(7*7)).to(device)
        s = imgSize[0]/2**(level-1)
        self.w = fspecial_gauss(s-7+1, s/4, 1).to(device)
        self.SP = SteerablePyramid(imgSize=imgSize, K=ori, N=level, hilb=True,device=device)
        # Move SP components to device
        for i in range(len(self.SP.indF)):
            if self.SP.indF[i] is not None:
                self.SP.indF[i] = self.SP.indF[i].to(device)
            if self.SP.indB[i] is not None:
                self.SP.indB[i] = self.SP.indB[i].to(device)

    def abs(self, x):
        return torch.sqrt(x[:,0,...]**2+x[:,1,...]**2+1e-12)

    def conj(self, x, y):
        a = x[:,0,...]
        b = x[:,1,...]
        c = y[:,0,...]
        d = -y[:,1,...]
        return torch.stack((a*c-b*d,b*c+a*d),dim=1)

    def conv2d_complex(self, x, win, groups = 1):
        real = F.conv2d(x[:,0,...], win, groups = groups)
        imaginary = F.conv2d(x[:,1,...], win, groups = groups)
        return torch.stack((real,imaginary),dim=1)

    def cw_ssim(self, x, y):
        cw_x = self.SP(x)
        cw_y = self.SP(y)
        bandind = self.level
        band_cssim = []
        for i in range(self.ori):
            band1 = cw_x[bandind][:,:,:,i,:,:].to(self.device)
            band2 = cw_y[bandind][:,:,:,i,:,:].to(self.device)
            corr = self.conj(band1,band2)
            corr_band = self.conv2d_complex(corr, self.win7, groups = self.channels)
            varr = (self.abs(band1))**2+(self.abs(band2))**2
            varr_band = F.conv2d(varr, self.win7, stride=1, padding=0, groups = self.channels)
            cssim_map = (2*self.abs(corr_band) + 1e-12)/(varr_band + 1e-12)
            band_cssim.append((cssim_map*self.w.repeat(cssim_map.shape[0],1,1,1)).sum([2,3]).mean(1))

        return torch.stack(band_cssim,dim=1).mean(1)

    def forward(self, x, y, as_loss=True, debug=False):
        x = x.to(self.device)
        y = y.to(self.device)
        if debug:
            print("\nCW-SSIM forward pass:")
            print(f"Input x device: {x.device}")
            print(f"Input y device: {y.device}")
            print(f"self.SP.indF[0] device: {self.SP.indF[0].device}")

        try:
            cw_x = self.SP(x)
            if debug:
                print("SP transform successful for x")
            cw_y = self.SP(y)
            if debug:
                print("SP transform successful for y")

            assert x.shape == y.shape
            x = x * 255
            y = y * 255
            if as_loss:
                score = self.cw_ssim(x, y)
                return 1 - score.mean()
            else:
                with torch.no_grad():
                    score = self.cw_ssim(x, y)
                return score

        except Exception as e:
            print(f"Error in CW-SSIM forward pass: {str(e)}")
            print(f"Exception type: {type(e)}")
            import traceback
            print(traceback.format_exc())
            raise

def calculate_average_cw_ssim_from_folders():
    """
    从两个指定的文件夹中读取一一对应的图像，计算并返回它们的平均 CW-SSIM 分数。
    图像文件名可以是随机的，但数量必须相同，且排序后能够正确配对。
    """
    # --- 1. 在代码内部指定你的文件夹路径 ---
    # 请将下面的路径替换为你自己的文件夹A和文件夹B的绝对路径
    FOLDER_A_PATH = '/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face/LBBDM-Skull2Face/sample_to_eval/200' # 例如: '/root/results/generated_images'
    FOLDER_B_PATH = '/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face/LBBDM-Skull2Face/sample_to_eval/ground_truth' # 例如: '/root/data/ground_truth_images'

    # FOLDER_A_PATH = '/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face_lbbdm/LBBDM-f4/sample_to_eval/200'  # 例如: '/root/results/generated_images'
    # FOLDER_B_PATH = '/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face_lbbdm/LBBDM-f4/sample_to_eval/ground_truth'  # 例如: '/root/data/ground_truth_images'

    # 生成图像所在的文件夹'/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face_lbbdm/LBBDM-f4/sample_to_eval/200'
    # GENERATED_IMAGE_DIR = '/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face/LBBDM-Skull2Face/sample_to_eval/200'
    # # 真实图像所在的文件夹
    # GROUND_TRUTH_DIR = '/root/autodl-tmp/ConditionalBBDM-for-VHR-SAR-to-Optical-main/results/Skull2Face/LBBDM-Skull2Face/sample_to_eval/ground_truth'


    # --- 2. 配置参数 ---
    IMAGE_SIZE = [256, 256] # 请确保这个尺寸与你的图像尺寸一致，或者是它们的最大公约数
    IS_GRAYSCALE = True # 如果是灰度图，请保持True；如果是RGB图，请改为False
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {DEVICE}")

    # --- 3. 获取并验证文件列表 ---
    supported_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')

    try:
        filenames_a = sorted([f for f in os.listdir(FOLDER_A_PATH) if f.lower().endswith(supported_extensions)])
        filenames_b = sorted([f for f in os.listdir(FOLDER_B_PATH) if f.lower().endswith(supported_extensions)])
    except FileNotFoundError as e:
        print(f"错误：文件夹未找到 - {e.filename}")
        return

    if not filenames_a or not filenames_b:
        print("错误：一个或两个文件夹为空，或不包含任何支持的图像文件。")
        return

    if len(filenames_a) != len(filenames_b):
        print(f"警告：两个文件夹中的文件数量不同！Folder A 有 {len(filenames_a)} 个文件, Folder B 有 {len(filenames_b)} 个文件。")
        print("程序将只处理数量较少的那部分文件。")
        min_num_files = min(len(filenames_a), len(filenames_b))
        filenames_a = filenames_a[:min_num_files]
        filenames_b = filenames_b[:min_num_files]

    num_pairs = len(filenames_a)
    print(f"找到 {num_pairs} 对图像进行配对和计算...")

    # --- 4. 初始化 CW-SSIM 模型 ---
    channels = 1 if IS_GRAYSCALE else 3
    model = CW_SSIM(imgSize=IMAGE_SIZE, channels=channels, level=4, ori=8, device=DEVICE)
    model.eval() # 设置为评估模式

    total_score = 0.0
    successful_pairs = 0

    # --- 5. 遍历、配对并计算 ---
    with torch.no_grad(): # 在评估时关闭梯度计算，节省资源
        for filename_a, filename_b in tqdm(zip(filenames_a, filenames_b), total=num_pairs, desc="计算CW-SSIM"):
            path_a = os.path.join(FOLDER_A_PATH, filename_a)
            path_b = os.path.join(FOLDER_B_PATH, filename_b)

            try:
                # 加载图像
                img_a_pil = Image.open(path_a)
                img_b_pil = Image.open(path_b)

                # 转换为灰度图（如果需要）
                if IS_GRAYSCALE:
                    img_a_pil = img_a_pil.convert("L")
                    img_b_pil = img_b_pil.convert("L")
                else:
                    img_a_pil = img_a_pil.convert("RGB")
                    img_b_pil = img_b_pil.convert("RGB")

                # 使用 prepare_image 函数进行预处理 (来自你的 utils.py)
                # 假设 prepare_image 会将图像 resize 到 IMAGE_SIZE 并转换为张量
                img_a_tensor = prepare_image(img_a_pil, repeatNum=channels).unsqueeze(0).to(DEVICE)
                img_b_tensor = prepare_image(img_b_pil, repeatNum=channels).unsqueeze(0).to(DEVICE)
                for name, t in (('img_a_tensor', img_a_tensor), ('img_b_tensor', img_b_tensor)):
                    if torch.isnan(t).any() or torch.isinf(t).any():
                        print(f'⚠️ 输入{name}存在 NaN 或 Inf，跳过该对图像')
                        raise ValueError(f'{name} 包含 NaN/Inf')

                # 计算单对图像的 CW-SSIM 分数
                score = model(img_a_tensor, img_b_tensor, as_loss=False)

                total_score += score.item()
                successful_pairs += 1

            except Exception as e:
                print(f"\n处理图像对时出错: ({filename_a}, {filename_b})")
                print(f"错误信息: {e}")

    # --- 6. 计算并打印最终结果 ---
    if successful_pairs > 0:
        average_score = total_score / successful_pairs
        print("\n----------------------------------------")
        print("计算完成!")
        print(f"成功处理 {successful_pairs} / {num_pairs} 对图像。")
        print(f"平均 CW-SSIM 分数: {average_score:.6f}")
        print("----------------------------------------")
        return average_score
    else:
        print("\n错误：没有任何一对图像被成功处理。")
        return None

# --- 主程序入口 ---
if __name__ == '__main__':
    calculate_average_cw_ssim_from_folders()