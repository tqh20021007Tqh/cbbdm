# 在datasets/目录下新建SkulltoFaceDataset.py
import os
from PIL import Image
from torch.utils.data import Dataset

class SkulltoFaceDataset(Dataset):
    def __init__(self, dataset_path, split='train', img_size=256, transform=None):
        self.root = os.path.join(dataset_path, split)
        self.input_dir = os.path.join(self.root, "A")  # 颅骨文件夹
        self.target_dir = os.path.join(self.root, "B")  # 颅面文件夹
        self.img_size = img_size
        self.transform = transform
        # 获取成对图片列表（确保A/B文件名一致）
        self.filenames = [f for f in os.listdir(self.input_dir) if f.endswith(('png', 'jpg'))]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        # 加载输入（颅骨）和目标（颅面）图片
        input_img = Image.open(os.path.join(self.input_dir, filename)).convert('RGB')
        target_img = Image.open(os.path.join(self.target_dir, filename)).convert('RGB')
        # 应用预处理（如resize、归一化，复用原项目的transform）
        if self.transform:
            input_img = self.transform(input_img)
            target_img = self.transform(target_img)
        return {'input': input_img, 'target': target_img, 'filename': filename}