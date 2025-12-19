import argparse
import os
import yaml
import copy
import torch
import random
import numpy as np

from utils import dict2namespace
from utils import get_runner
from utils import namespace2dict 
import torch.multiprocessing as mp
import torch.distributed as dist

def parse_args_and_config():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])
    parser.add_argument('-c', '--config', type=str, default='', help='Path to the config file')
    parser.add_argument('-s', '--seed', type=int, default=1234, help='Random seed')
    parser.add_argument('-r', '--result_path', type=str, default='results', help="The directory to save results")
    parser.add_argument('-t', '--train', action='store_true', default=False, help='train the model')
    parser.add_argument('--sample_at_start', action='store_true', default=False, help='sample at start(for debug)')
    parser.add_argument('--save_top', action='store_true', default=False, help="save top loss checkpoint")
    parser.add_argument('--sample_to_eval', action='store_true', default=True, help='sample for evaluation')
    parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids, 0,1,2,3 cpu=-1')
    parser.add_argument('--port', type=str, default='12355', help='DDP master port')
    parser.add_argument('--resume_model', type=str, default=None, help='model checkpoint')
    parser.add_argument('--resume_optim', type=str, default=None, help='optimizer checkpoint')
    parser.add_argument('--max_epoch', type=int, default=None, help='optimizer checkpoint')
    parser.add_argument('--max_steps', type=int, default=None, help='optimizer checkpoint')
    # 新增：硬件适配参数（覆盖配置文件）
    parser.add_argument('--batch_size', type=int, default=None, help='Override batch size for PConv/DSPM')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        dict_config = yaml.load(f, Loader=yaml.FullLoader)

    # 核心修改1：强制覆盖batch_size（适配PConv显存）
    if args.batch_size is not None:
        dict_config['data']['train']['batch_size'] = args.batch_size
        dict_config['data']['val']['batch_size'] = args.batch_size
        dict_config['data']['test']['batch_size'] = args.batch_size
    else:
        # 若无传入，强制将batch_size限制为≤4
        for split in ['train', 'val', 'test']:
            if dict_config['data'].get(split, {}).get('batch_size', 8) > 4:
                dict_config['data'][split]['batch_size'] = 4

    namespace_config = dict2namespace(dict_config)
    namespace_config.args = args

    if args.resume_model is not None:
        namespace_config.model.model_load_path = args.resume_model
    if args.resume_optim is not None:
        namespace_config.model.optim_sche_load_path = args.resume_optim
    if args.max_epoch is not None:
        namespace_config.training.n_epochs = args.max_epoch
    if args.max_steps is not None:
        namespace_config.training.n_steps = args.max_steps

    # 核心修改2：补充训练设备/混合精度配置（默认关闭AMP）
    if not hasattr(namespace_config.training, 'use_amp'):
        namespace_config.training.use_amp = False
    if not hasattr(namespace_config.training, 'grad_clip_norm'):
        namespace_config.training.grad_clip_norm = 1.0

    dict_config = namespace2dict(namespace_config)

    return namespace_config, dict_config


def set_random_seed(SEED=1234):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # 核心修改3：禁用TF32（适配PConv/DSPM的精度稳定性）
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

def DDP_run_fn(rank, world_size, config):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = config.args.port
    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    set_random_seed(config.args.seed)

    local_rank = dist.get_rank()
    torch.cuda.set_device(local_rank)
    config.training.device = [torch.device("cuda:%d" % local_rank)]
    print('using device:', config.training.device)
    config.training.local_rank = local_rank
    # 核心修改4：DDP模式下强制单卡batch_size≤2（避免多卡显存溢出）
    if config.training.use_DDP:
        for split in ['train', 'val', 'test']:
            if hasattr(config.data, split) and getattr(config.data, split).batch_size > 2:
                setattr(config.data, split, 'batch_size', 2)
    runner = get_runner(config.runner, config)
    if config.args.train:
        runner.train()
    else:
        with torch.no_grad():
            runner.test()
    # 核心修改5：DDP结束后清理进程组
    dist.destroy_process_group()
    return

def CPU_singleGPU_launcher(config):
    set_random_seed(config.args.seed)
    runner = get_runner(config.runner, config)
    if config.args.train:
        runner.train()
    else:
        with torch.no_grad():
            runner.test()
    return

def DDP_launcher(world_size, run_fn, config):
    # 核心修改6：设置多进程启动方式（适配Windows/Linux）
    mp.set_start_method('spawn', force=True)
    mp.spawn(run_fn,
             args=(world_size, copy.deepcopy(config)),
             nprocs=world_size,
             join=True)

def main():
    nconfig, dconfig = parse_args_and_config()
    args = nconfig.args

    # 核心修改7：打印关键适配参数（便于调试）
    print("===== PConv/DSPM Compatibility Config =====")
    print(f"Batch Size (train/val/test): {nconfig.data.train.batch_size}/{nconfig.data.val.batch_size}/{nconfig.data.test.batch_size}")
    print(f"Use AMP: {nconfig.training.use_amp}")
    print(f"Grad Clip Norm: {nconfig.training.grad_clip_norm}")
    print(f"GPU IDs: {args.gpu_ids}, DDP: {nconfig.training.use_DDP}")
    print("===========================================")

    gpu_ids = args.gpu_ids
    if gpu_ids == "-1": # Use CPU
        nconfig.training.use_DDP = False
        nconfig.training.device = [torch.device("cpu")]
        CPU_singleGPU_launcher(nconfig)
    else:
        gpu_list = gpu_ids.split(",")
        if len(gpu_list) > 1:
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu_ids
            nconfig.training.use_DDP = True
            DDP_launcher(world_size=len(gpu_list), run_fn=DDP_run_fn, config=nconfig)
        else:
            nconfig.training.use_DDP = False
            nconfig.training.device = [torch.device(f"cuda:{gpu_list[0]}")]
            CPU_singleGPU_launcher(nconfig)
    return

if __name__ == "__main__":
    # 核心修改8：限制线程数（避免CPU过载）
    torch.set_num_threads(1)
    main()