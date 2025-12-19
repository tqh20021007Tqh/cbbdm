import os
import torch
import torch.nn as nn
from PIL import Image
from datetime import datetime
from torchvision.utils import make_grid, save_image
from Register import Registers
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from datasets.custom import CustomSingleDataset, CustomAlignedDataset, CustomInpaintingDataset


def remove_file(fpath):
    if os.path.exists(fpath):
        os.remove(fpath)


def make_dir(dir):
    os.makedirs(dir, exist_ok=True)
    return dir


def make_save_dirs(args, prefix, suffix=None, with_time=False):
    time_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S") if with_time else ""
    suffix = suffix if suffix is not None else ""

    result_path = make_dir(os.path.join(args.result_path, prefix, suffix, time_str))
    image_path = make_dir(os.path.join(result_path, "image"))
    log_path = make_dir(os.path.join(result_path, "log"))
    checkpoint_path = make_dir(os.path.join(result_path, "checkpoint"))
    sample_path = make_dir(os.path.join(result_path, "samples"))
    sample_to_eval_path = make_dir(os.path.join(result_path, "sample_to_eval"))
    print("create output path " + result_path)
    return image_path, checkpoint_path, log_path, sample_path, sample_to_eval_path


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('Parameter') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


def get_optimizer(optim_config, parameters):
    if optim_config.optimizer == 'Adam':
        return torch.optim.Adam(parameters, lr=optim_config.lr, weight_decay=optim_config.weight_decay,
                                betas=(optim_config.beta1, 0.999))
    elif optim_config.optimizer == 'AdamW':
        return torch.optim.AdamW(parameters, lr=optim_config.lr, weight_decay=optim_config.weight_decay,
                                 betas=(optim_config.beta1, 0.999))
    elif optim_config.optimizer == 'RMSProp':
        return torch.optim.RMSprop(parameters, lr=optim_config.lr, weight_decay=optim_config.weight_decay)
    elif optim_config.optimizer == 'SGD':
        return torch.optim.SGD(parameters, lr=optim_config.lr, momentum=0.9)

    else:
        return NotImplementedError('Optimizer {} not understood.'.format(optim_config.optimizer))


import torchvision.transforms as transforms


def get_dataset(data_config):
    """
    最终版修复：
    1. 完全移除transform参数传递（CustomAlignedDataset不支持）
    2. 数据集内部自行处理图像预处理
    3. 极致兼容配置文件属性缺失问题
    """
    # 1. 兼容配置文件路径属性
    default_data_root = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'datasets')
    train_path = None
    val_path = None
    test_path = None

    # 优先级：dataset_path.train > dataset_name > 默认路径
    if hasattr(data_config, 'dataset_path'):
        if isinstance(data_config.dataset_path, dict) and hasattr(data_config.dataset_path, 'train'):
            train_path = data_config.dataset_path.train
            val_path = data_config.dataset_path.val
            test_path = data_config.dataset_path.test
        else:
            train_path = val_path = test_path = data_config.dataset_path
    elif hasattr(data_config, 'dataset_name'):
        train_path = os.path.join(default_data_root, data_config.dataset_name, 'train')
        val_path = os.path.join(default_data_root, data_config.dataset_name, 'val')
        test_path = os.path.join(default_data_root, data_config.dataset_name, 'test')
    else:
        train_path = os.path.join(default_data_root, 'train')
        val_path = os.path.join(default_data_root, 'val')
        test_path = os.path.join(default_data_root, 'test')

    # 2. 创建默认路径（避免路径不存在）
    for path in [train_path, val_path, test_path]:
        if path and not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
            # 创建sar/optical子目录
            os.makedirs(os.path.join(path, 'sar'), exist_ok=True)
            os.makedirs(os.path.join(path, 'optical'), exist_ok=True)
            print(f"Created default dataset dir: {path}")

    # 3. 解析基础配置（仅传递数据集内部支持的参数）
    image_size = getattr(data_config.dataset_config, 'image_size', 256)
    flip = getattr(data_config.dataset_config, 'flip', False)
    to_normal = getattr(data_config.dataset_config, 'to_normal', True)

    # 4. 初始化数据集（完全不传递transform参数）
    train_dataset = None
    val_dataset = None
    test_dataset = None

    try:
        dataset_cls = Registers.datasets[data_config.dataset_type]

        # CustomAlignedDataset 专用初始化（无transform参数）
        if data_config.dataset_type == 'CustomAlignedDataset':
            train_dataset = dataset_cls(
                root=train_path,
                stage='train',
                image_size=image_size,
                flip=flip,
                to_normal=to_normal
            )
            val_dataset = dataset_cls(
                root=val_path,
                stage='val',
                image_size=image_size,
                flip=False,
                to_normal=to_normal
            )
            test_dataset = dataset_cls(
                root=test_path,
                stage='test',
                image_size=image_size,
                flip=False,
                to_normal=to_normal
            )
        # 其他数据集类型兼容
        else:
            train_dataset = dataset_cls(
                data_config.dataset_config,
                stage='train'
            )
            val_dataset = dataset_cls(
                data_config.dataset_config,
                stage='val'
            )
            test_dataset = dataset_cls(
                data_config.dataset_config,
                stage='test'
            )
    except Exception as e:
        print(f"Dataset init warning: {e}, use minimal init")
        # 最小化初始化（仅传root和stage）
        train_dataset = dataset_cls(root=train_path, stage='train')
        val_dataset = dataset_cls(root=val_path, stage='val')
        test_dataset = dataset_cls(root=test_path, stage='test')

    return train_dataset, val_dataset, test_dataset


@torch.no_grad()
def save_single_image(image, save_path, file_name, to_normal=True):
    image = image.detach().clone()
    if to_normal:
        image = image.mul_(0.5).add_(0.5).clamp_(0, 1.)
    image = image.mul_(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
    im = Image.fromarray(image)
    im.save(os.path.join(save_path, file_name))


@torch.no_grad()
def get_image_grid(batch, grid_size=4, to_normal=True):
    batch = batch.detach().clone()
    image_grid = make_grid(batch, nrow=grid_size)
    if to_normal:
        image_grid = image_grid.mul_(0.5).add_(0.5).clamp_(0, 1.)
    image_grid = image_grid.mul_(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
    return image_grid