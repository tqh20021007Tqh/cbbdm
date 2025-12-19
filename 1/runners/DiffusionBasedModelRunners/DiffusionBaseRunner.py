import os
import torch
import torch.utils.checkpoint as checkpoint
from torch.utils.data import DataLoader  # 核心修复：导入正确的DataLoader
from abc import ABC
from PIL import Image
from tqdm.autonotebook import tqdm
from runners.BaseRunner import BaseRunner
from runners.utils import get_image_grid


class DiffusionBaseRunner(BaseRunner, ABC):
    def __init__(self, config):
        super().__init__(config)
        # 兼容PyTorch<2.0：移除set_checkpoint_device
        if self.config.training.device and len(self.config.training.device) > 0:
            print(f"Checkpoint device compatibility mode (PyTorch<2.0): {self.config.training.device[0]}")
        else:
            print("Checkpoint device: CPU (compatibility mode)")
        # 初始化全局步长
        self.global_step = 0

    def save_images(self, all_samples, sample_path, grid_size=4, gif_interval=-1, save_interval=100,
                    head_threshold=10000, tail_threshold=0, writer_tag=None):
        dataset_config = self.config.data.dataset_config
        batch_size = all_samples[-1].shape[0]
        imgs = []
        for i, sample in enumerate(tqdm(all_samples, total=len(all_samples), desc='saving images')):
            if (
                    gif_interval > 0 and i % gif_interval == 0) or i % save_interval == 0 or i > head_threshold or i < tail_threshold:
                sample = sample.view(batch_size, dataset_config.channels,
                                     dataset_config.image_size, dataset_config.image_size)

                image_grid = get_image_grid(sample, grid_size, to_normal=dataset_config.to_normal)
                im = Image.fromarray(image_grid)
                if gif_interval > 0 and i % gif_interval == 0:
                    imgs.append(im)

                if i % save_interval == 0 or i > head_threshold or i < tail_threshold:
                    im.save(os.path.join(sample_path, 'image_{}.png'.format(i)))

        image_grid = get_image_grid(all_samples[-1], grid_size, to_normal=dataset_config.to_normal)
        im = Image.fromarray(image_grid)
        im.save(os.path.join(sample_path, 'image_out.png'))

        if writer_tag is not None and hasattr(self, 'writer'):
            self.writer.add_image(writer_tag, image_grid, self.global_step, dataformats='HWC')

        if gif_interval > 0 and len(imgs) > 0:
            imgs[0].save(os.path.join(sample_path, "movie.gif"), save_all=True, append_images=imgs[1:],
                         duration=1, loop=0)

    def train(self):
        self.start_epoch = 0
        self.best_loss = float('inf')
        self.train_loader = self._get_dataloader(stage='train')
        self.val_loader = self._get_dataloader(stage='val') if hasattr(self, '_get_dataloader') else None

        for epoch in range(self.start_epoch, self.config.training.n_epochs):
            print(f"\nEpoch {epoch + 1}/{self.config.training.n_epochs}")
            self.net.train()
            epoch_loss = 0.0
            pbar = tqdm(self.train_loader, total=len(self.train_loader), desc='Training')

            for batch_idx, batch in enumerate(pbar):
                loss = self.train_step(batch, epoch, self.global_step)
                epoch_loss += loss.item()

                pbar.set_postfix({'batch_loss': loss.item(), 'global_step': self.global_step})
                self.global_step += 1

                if hasattr(self.config.training,
                           'sample_freq') and self.config.training.sample_freq > 0 and self.global_step % self.config.training.sample_freq == 0:
                    self.sample(self.net, batch, self.sample_path, stage='train')

            avg_epoch_loss = epoch_loss / len(self.train_loader)
            print(f"Epoch {epoch + 1} Average Loss: {avg_epoch_loss:.4f}")

            if hasattr(self, 'schedulers') and len(self.schedulers) > 0:
                if self.config.model.BB.optimizer.optimizer == 'AdamW':
                    self.schedulers[0].step()
                else:
                    self.schedulers[0].step(avg_epoch_loss)

            if self.val_loader is not None and hasattr(self.config.training,
                                                       'val_freq') and epoch % self.config.training.val_freq == 0:
                self._validate(epoch)

            if hasattr(self.config.training, 'save_freq') and epoch % self.config.training.save_freq == 0:
                self._save_checkpoint(epoch, avg_epoch_loss)

    def _get_dataloader(self, stage='train'):
        """
        核心修复：
        1. 从torch.utils.data导入DataLoader（而非runners.utils）
        2. 仅从runners.utils导入get_dataset
        """
        from runners.utils import get_dataset  # 仅导入get_dataset

        if stage == 'train':
            train_dataset, _, _ = get_dataset(self.config.data)
            return DataLoader(  # 使用torch的DataLoader
                train_dataset,
                batch_size=self.config.data.train.batch_size,
                shuffle=True,
                num_workers=0,
                drop_last=True
            )
        elif stage == 'val':
            _, val_dataset, _ = get_dataset(self.config.data)
            return DataLoader(  # 使用torch的DataLoader
                val_dataset,
                batch_size=self.config.data.val.batch_size if hasattr(self.config.data, 'val') else 4,
                shuffle=False,
                num_workers=0
            )
        return None

    def _validate(self, epoch):
        self.net.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(self.val_loader, total=len(self.val_loader), desc='Validating'):
                loss = self.loss_fn(self.net, batch, epoch, self.global_step, stage='val', write=True)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(self.val_loader)
        print(f"Epoch {epoch + 1} Validation Loss: {avg_val_loss:.4f}")
        if hasattr(self, 'writer'):
            self.writer.add_scalar('loss/val_epoch', avg_val_loss, epoch)

    def _save_checkpoint(self, epoch, loss):
        if not hasattr(self, 'checkpoint_path'):
            self.checkpoint_path = os.path.join(self.config.args.result_path, 'checkpoints')
            os.makedirs(self.checkpoint_path, exist_ok=True)

        model_states, optim_states = self.get_checkpoint_states()
        checkpoint_dict = {
            'epoch': epoch,
            'model': model_states,
            'optimizer': optim_states,
            'loss': loss,
            'global_step': self.global_step
        }

        torch.save(checkpoint_dict, os.path.join(self.checkpoint_path, 'latest.pth'))
        if loss < self.best_loss:
            self.best_loss = loss
            torch.save(checkpoint_dict, os.path.join(self.checkpoint_path, 'best.pth'))
            print(f"Best checkpoint saved at epoch {epoch + 1} (Loss: {loss:.4f})")

    def train_step(self, batch, epoch, step):
        raise NotImplementedError(
            "Subclasses (e.g., BBDMRunner) must implement train_step with PConv/DSPM compatibility logic!"
        )