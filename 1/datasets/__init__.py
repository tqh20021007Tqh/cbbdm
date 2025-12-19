# 导入你创建的SkulltoFaceDataset类
from .SkulltoFaceDataset import SkulltoFaceDataset

# 注册数据集（后续可添加其他数据集）
DATASET_REGISTRY = {
    "SkulltoFace": SkulltoFaceDataset
}

# 提供一个函数供其他模块调用数据集
def get_dataset(dataset_type):
    if dataset_type not in DATASET_REGISTRY:
        raise ValueError(f"Dataset type {dataset_type} not found in registry.")
    return DATASET_REGISTRY[dataset_type]