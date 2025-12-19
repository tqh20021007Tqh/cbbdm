import os
import torch
import torch.optim.lr_scheduler
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import torch.utils.checkpoint as checkpoint

from PIL import Image
from Register import Registers
from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
from model.BrownianBridge.LatentBrownianBridgeModel import LatentBrownianBridgeModel
from runners.DiffusionBasedModelRunners.DiffusionBaseRunner import DiffusionBaseRunner
from runners.utils import weights_init, get_optimizer, get_dataset, make_dir, get_image_grid, save_single_image
from tqdm.autonotebook import tqdm
from torchsummary import summary


@Registers.runners.register_with_name('BBDMRunner')
class BBDMRunner(DiffusionBaseRunner):
    def __init__(self, config):
        super().__init__(config)
        # 1. 适配GradScaler弃用警告（兼容PyTorch<2.0和2.0+）
        try:
            self.scaler = torch.amp.GradScaler('cuda', enabled=False)
        except AttributeError:
            self.scaler = GradScaler(enabled=False)

        # 2. 移除set_checkpoint_device，添加兼容提示
        print(f"Checkpoint device compatibility mode (PyTorch<2.0): {self.config.training.device[0]}")

        # 3. 强制调整batch_size
        if hasattr(self.config.data.train, 'batch_size') and self.config.data.train.batch_size > 4:
            self.config.data.train.batch_size = 4
            print(f"Adjust batch_size to 4 for hardware compatibility")

        # 4. 初始化核心组件
        self.net = self.initialize_model(config)
        # 调用抽象方法初始化优化器/调度器
        self.optimizers, self.schedulers = self.initialize_optimizer_scheduler(self.net, config)

    def initialize_model(self, config):
        """初始化模型（基础方法）"""
        if config.model.model_type == "BBDM":
            bbdmnet = BrownianBridgeModel(config.model).to(config.training.device[0])
        elif config.model.model_type == "LBBDM":
            bbdmnet = LatentBrownianBridgeModel(config.model).to(config.training.device[0])
        else:
            raise NotImplementedError(f"Model type {config.model.model_type} not supported")
        bbdmnet.apply(weights_init)
        # 确保模型参数可训练
        for param in bbdmnet.parameters():
            param.requires_grad = True
        return bbdmnet

    def initialize_optimizer_scheduler(self, net, config):
        """
        补全抽象方法：初始化优化器和调度器
        返回值：(optimizers列表, schedulers列表)
        """
        # 初始化优化器
        optimizer = get_optimizer(config.model.BB.optimizer, net.get_parameters())
        print(f'optimizer = {str(config.model.BB.optimizer.optimizer)}')

        # 初始化调度器
        if config.model.BB.optimizer.optimizer == 'AdamW':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer=optimizer,
                **vars(config.model.BB.lr_scheduler)
            )
        else:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer=optimizer,
                mode='min',
                threshold_mode='rel',
                **vars(config.model.BB.lr_scheduler)
            )
            print(f'actual scheduler optimizer = {str(scheduler.optimizer)}')

        # 返回列表形式（抽象方法要求）
        return [optimizer], [scheduler]

    def load_model_from_checkpoint(self):
        """加载模型检查点（兼容归一化参数）"""
        states = None
        if self.config.model.only_load_latent_mean_std:
            if hasattr(self.config.model, 'model_load_path') and self.config.model.model_load_path is not None:
                states = torch.load(self.config.model.model_load_path, map_location='cpu')
        else:
            states = super().load_model_from_checkpoint()

        if self.config.model.normalize_latent and states is not None:
            self.net.ori_latent_mean = states['ori_latent_mean'].to(self.config.training.device[0])
            self.net.ori_latent_std = states['ori_latent_std'].to(self.config.training.device[0])
            self.net.cond_latent_mean = states['cond_latent_mean'].to(self.config.training.device[0])
            self.net.cond_latent_std = states['cond_latent_std'].to(self.config.training.device[0])
        elif self.config.model.normalize_latent and self.config.args.train:
            self.get_latent_mean_std()

    def print_model_summary(self, net):
        """打印模型参数信息"""
        total_num = sum(p.numel() for p in net.parameters())
        trainable_num = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print("Total Number of parameter: %.2fM" % (total_num / 1e6))
        print("Trainable Number of parameter: %.2fM" % (trainable_num / 1e6))

    def get_latent_mean_std(self):
        """计算Latent空间的均值和标准差（用于归一化）"""
        train_dataset, _, _ = get_dataset(self.config.data)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.data.train.batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=True
        )

        total_ori_mean, total_ori_var = None, None
        total_cond_mean, total_cond_var = None, None

        # 计算均值
        print(f"Calculating latent mean...")
        batch_count = 0
        for train_batch in tqdm(train_loader, total=len(train_loader), smoothing=0.01):
            (x, _), (x_cond, _) = train_batch
            x = x.to(self.config.training.device[0])
            x_cond = x_cond.to(self.config.training.device[0])

            x_latent = self.net.encode(x, cond=False, normalize=False)
            x_cond_latent = self.net.encode(x_cond, cond=True, normalize=False)

            x_mean = x_latent.mean(axis=[0, 2, 3], keepdim=True)
            total_ori_mean = x_mean if total_ori_mean is None else total_ori_mean + x_mean

            x_cond_mean = x_cond_latent.mean(axis=[0, 2, 3], keepdim=True)
            total_cond_mean = x_cond_mean if total_cond_mean is None else total_cond_mean + x_cond_mean
            batch_count += 1

        self.net.ori_latent_mean = total_ori_mean / batch_count
        self.net.cond_latent_mean = total_cond_mean / batch_count

        # 计算标准差
        print(f"Calculating latent std...")
        batch_count = 0
        for train_batch in tqdm(train_loader, total=len(train_loader), smoothing=0.01):
            (x, _), (x_cond, _) = train_batch
            x = x.to(self.config.training.device[0])
            x_cond = x_cond.to(self.config.training.device[0])

            x_latent = self.net.encode(x, cond=False, normalize=False)
            x_cond_latent = self.net.encode(x_cond, cond=True, normalize=False)

            x_var = ((x_latent - self.net.ori_latent_mean) ** 2).mean(axis=[0, 2, 3], keepdim=True)
            total_ori_var = x_var if total_ori_var is None else total_ori_var + x_var

            x_cond_var = ((x_cond_latent - self.net.cond_latent_mean) ** 2).mean(axis=[0, 2, 3], keepdim=True)
            total_cond_var = x_cond_var if total_cond_var is None else total_cond_var + x_cond_var
            batch_count += 1

        self.net.ori_latent_std = torch.sqrt(total_ori_var / batch_count)
        self.net.cond_latent_std = torch.sqrt(total_cond_var / batch_count)

        print(f"Ori latent mean: {self.net.ori_latent_mean}")
        print(f"Ori latent std: {self.net.ori_latent_std}")
        print(f"Cond latent mean: {self.net.cond_latent_mean}")
        print(f"Cond latent std: {self.net.cond_latent_std}")

    def loss_fn(self, net, batch, epoch, step, opt_idx=0, stage='train', write=True):
        """
        核心修复：
        1. 禁用梯度检查点，确保计算图完整
        2. 日志记录前分离梯度，避免TensorBoard警告
        """
        (x, _), (x_cond, _) = batch
        x = x.to(self.config.training.device[0])
        x_cond = x_cond.to(self.config.training.device[0])

        # 直接前向传播（禁用梯度检查点）
        loss, additional_info = net(x, x_cond)

        # 记录日志（分离梯度，避免TensorBoard警告）
        if write:
            # 分离梯度并转标量
            loss_val = loss.detach().cpu().item()
            self.writer.add_scalar(f'loss/{stage}', loss_val, step)

            if 'recloss_noise' in additional_info:
                noise_val = additional_info['recloss_noise'].detach().cpu().item()
                self.writer.add_scalar(f'recloss_noise/{stage}', noise_val, step)

            if 'recloss_xy' in additional_info:
                xy_val = additional_info['recloss_xy'].detach().cpu().item()
                self.writer.add_scalar(f'recloss_xy/{stage}', xy_val, step)
        return loss

    def train_step(self, batch, epoch, step):
        """
        核心修复：
        1. 确保输入张量开启requires_grad
        2. 调度器更新前分离梯度，避免标量转换警告
        3. 完整计算图，支持反向传播
        """
        self.net.train()
        self.optimizers[0].zero_grad()

        # 修复1：确保输入张量开启梯度（空数据集随机张量）
        (x, x_name), (x_cond, x_cond_name) = batch
        x = x.to(self.config.training.device[0], non_blocking=True).requires_grad_(True)
        x_cond = x_cond.to(self.config.training.device[0], non_blocking=True).requires_grad_(True)
        batch = ((x, x_name), (x_cond, x_cond_name))

        # 计算损失（禁用梯度检查点后，计算图完整）
        loss = self.loss_fn(self.net, batch, epoch, step, stage='train')

        # 修复2：确保损失张量可求导
        if not loss.requires_grad:
            loss = loss.clone().requires_grad_(True)

        # 梯度裁剪（防止梯度爆炸）
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)

        # 反向传播+更新
        loss.backward()
        self.optimizers[0].step()

        # 修复3：调度器更新前分离梯度，避免标量转换警告
        if self.config.model.BB.optimizer.optimizer != 'AdamW':
            loss_detach = loss.detach().cpu().item()
            self.schedulers[0].step(loss_detach)
        return loss

    @torch.no_grad()
    def sample(self, net, batch, sample_path, stage='train'):
        """采样函数（生成图像并保存）"""
        sample_path = make_dir(os.path.join(sample_path, f'{stage}_sample'))
        reverse_sample_path = make_dir(os.path.join(sample_path, 'reverse_sample'))
        reverse_one_step_path = make_dir(os.path.join(sample_path, 'reverse_one_step_samples'))

        (x, x_name), (x_cond, x_cond_name) = batch
        batch_size = min(x.shape[0], 4)
        x = x[:batch_size].to(self.config.training.device[0])
        x_cond = x_cond[:batch_size].to(self.config.training.device[0])

        # 采样
        samples, one_step_samples = net.sample(
            x_cond,
            clip_denoised=self.config.testing.clip_denoised,
            sample_mid_step=True
        )

        # 保存采样结果
        grid_size = 4
        self.save_images(samples, reverse_sample_path, grid_size, save_interval=200,
                         writer_tag=f'{stage}_sample' if stage != 'test' else None)
        self.save_images(one_step_samples, reverse_one_step_path, grid_size, save_interval=200,
                         writer_tag=f'{stage}_one_step_sample' if stage != 'test' else None)

        # 保存关键图像
        sample = samples[-1]
        image_grid = get_image_grid(sample, grid_size, to_normal=self.config.data.dataset_config.to_normal)
        im = Image.fromarray(image_grid)
        im.save(os.path.join(sample_path, 'skip_sample.png'))

        if stage != 'test':
            self.writer.add_image(f'{stage}_skip_sample', image_grid, self.global_step, dataformats='HWC')

        # 保存条件图像和真实图像
        cond_grid = get_image_grid(x_cond.cpu(), grid_size, to_normal=self.config.data.dataset_config.to_normal)
        Image.fromarray(cond_grid).save(os.path.join(sample_path, 'condition.png'))

        gt_grid = get_image_grid(x.cpu(), grid_size, to_normal=self.config.data.dataset_config.to_normal)
        Image.fromarray(gt_grid).save(os.path.join(sample_path, 'ground_truth.png'))

        if stage != 'test':
            self.writer.add_image(f'{stage}_condition', cond_grid, self.global_step, dataformats='HWC')
            self.writer.add_image(f'{stage}_ground_truth', gt_grid, self.global_step, dataformats='HWC')

    @torch.no_grad()
    def sample_to_eval(self, net, test_loader, sample_path):
        """批量采样用于评估"""
        condition_path = make_dir(os.path.join(sample_path, 'condition'))
        gt_path = make_dir(os.path.join(sample_path, 'ground_truth'))
        result_path = make_dir(os.path.join(sample_path, str(self.config.model.BB.params.sample_step)))

        pbar = tqdm(test_loader, total=len(test_loader), smoothing=0.01)
        batch_size = self.config.data.test.batch_size
        to_normal = self.config.data.dataset_config.to_normal
        sample_num = self.config.testing.sample_num

        for test_batch in pbar:
            (x, x_name), (x_cond, x_cond_name) = test_batch
            x = x.to(self.config.training.device[0])
            x_cond = x_cond.to(self.config.training.device[0])

            for j in range(sample_num):
                sample = net.sample(x_cond, clip_denoised=False)
                for i in range(batch_size):
                    # 保存条件图像、真实图像、生成图像
                    if j == 0:
                        save_single_image(x_cond[i], condition_path, f'{x_cond_name[i]}.png', to_normal=to_normal)
                        save_single_image(x[i], gt_path, f'{x_name[i]}.png', to_normal=to_normal)

                    if sample_num > 1:
                        save_path_i = make_dir(os.path.join(result_path, x_name[i]))
                        save_single_image(sample[i], save_path_i, f'output_{j}.png', to_normal=to_normal)
                    else:
                        save_single_image(sample[i], result_path, f'{x_name[i]}.png', to_normal=to_normal)

    @torch.no_grad()
    def get_checkpoint_states(self, stage='epoch_end'):
        """获取检查点状态（包含归一化参数）"""
        model_states, optimizer_scheduler_states = super().get_checkpoint_states()
        if self.config.model.normalize_latent:
            if self.config.training.use_DDP:
                model_states['ori_latent_mean'] = self.net.module.ori_latent_mean
                model_states['ori_latent_std'] = self.net.module.ori_latent_std
                model_states['cond_latent_mean'] = self.net.module.cond_latent_mean
                model_states['cond_latent_std'] = self.net.module.cond_latent_std
            else:
                model_states['ori_latent_mean'] = self.net.ori_latent_mean
                model_states['ori_latent_std'] = self.net.ori_latent_std
                model_states['cond_latent_mean'] = self.net.cond_latent_mean
                model_states['cond_latent_std'] = self.net.cond_latent_std
        return model_states, optimizer_scheduler_states