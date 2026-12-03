import torch
from torch import nn
from torch.utils.data import DataLoader
from diffusers import DDPMScheduler
from accelerate import Accelerator, DistributedDataParallelKwargs
from tqdm.auto import tqdm
from torch.optim.swa_utils import AveragedModel
from utils.visualize import visualize_grid_bh, save_video_bh, save_video_bh_gif, safe_dir, visualize_grid_mri, save_video_mri
from utils.helper import print_model_size
from data import get_dataset
from model import SpatialTemporalDiffusionModel
from cores.scheduler import VPScheduler, DiffusionPFODE
import numpy as np
import wandb
import hydra
from diffusers.models.attention_processor import AttnProcessor2_0
import itertools


def train_vdm(cfg):
    image_dataset_cfg = cfg.dataset.image
    video_dataset_cfg = cfg.dataset.video
    diffusion_cfg = cfg.diffusion
    wandb_cfg = cfg.wandb
    training_cfg = diffusion_cfg.joint_training

    batch_size = training_cfg.batch_size
    frame_size = cfg.dataset.video.frames

    accelerator = Accelerator(kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    dtype = torch.float32
    device = accelerator.device
    if accelerator.is_main_process and wandb_cfg.is_wandb:
        wandb.init(project=wandb_cfg.project, name=wandb_cfg.name)
    

    image_dataset = get_dataset(**image_dataset_cfg)
    video_dataset = get_dataset(**video_dataset_cfg)
    image_dataset.summary()
    video_dataset.summary()
    
    image_dataloader = DataLoader(image_dataset, batch_size=batch_size * frame_size, shuffle=True, num_workers=training_cfg.num_workers, pin_memory=True, drop_last=True)
    video_dataloader = DataLoader(video_dataset, batch_size=batch_size, shuffle=True, num_workers=training_cfg.num_workers, pin_memory=True, drop_last=True)

    target_dir = safe_dir(cfg.target_dir)
    image_dir = safe_dir(target_dir / 'vdm_images')
    model_dir = safe_dir(target_dir / 'models')

    epoch = max([int(file.stem.split('_')[-1]) for file in model_dir.glob("ema_idm_*.pth")])
    idm = torch.load(model_dir / f"ema_idm_{epoch:04d}.pth")
    idm.set_attn_processor(AttnProcessor2_0())
    if training_cfg.get("gradient_checkpointing", False):
        idm.enable_gradient_checkpointing()
    idm = idm.to(dtype)
    print('Loading IDM model from epoch', epoch)
    for param in idm.parameters():
        param.requires_grad = True

    if cfg.get("vae", None) is not None:
        epoch = max([int(file.stem.split('_')[-1]) for file in model_dir.glob("ema_vae_*.pth")])
        vae = torch.load(model_dir / f"ema_vae_{epoch:04d}.pth")
        vae = vae.to(dtype)
        print('Loading VAE model from epoch', epoch)
        # freeze vae parameters
        for param in vae.parameters():
            param.requires_grad = False
    else:
        vae = None
    ema_idm = AveragedModel(idm, avg_fn=lambda avg_p, model_p, num_avg: (1 - training_cfg.ema_decay) * model_p + training_cfg.ema_decay * avg_p)
    print_model_size(idm)

    scheduler_cfg = diffusion_cfg.scheduler
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=scheduler_cfg.num_train_timesteps, 
        beta_start=scheduler_cfg.beta_start, 
        beta_end=scheduler_cfg.beta_end, 
        beta_schedule=scheduler_cfg.beta_schedule,
        clip_sample=scheduler_cfg.clip_sample,
    )

    optimizer = torch.optim.Adam(idm.parameters(), lr=training_cfg.lr)
    
    if vae is not None:
        idm, vae, optimizer, image_dataloader, video_dataloader = accelerator.prepare(idm, vae, optimizer, image_dataloader, video_dataloader)
    else:
        idm, optimizer, image_dataloader, video_dataloader = accelerator.prepare(idm, optimizer, image_dataloader, video_dataloader)
    image_dataloader_iter = iter(image_dataloader)

    print('+=========================================+')
    print('|  Start training Video Diffusion Model  |')
    print('+=========================================+')
    idm.train()
    for epoch in range(training_cfg.num_epochs):
        progress_bar = tqdm(video_dataloader, desc=f"Epoch {epoch+1}/{training_cfg.num_epochs}")
        for video in progress_bar:
            video = video.to(dtype)
            with torch.no_grad():
                if vae is not None:
                    video = video.view(-1, *video.shape[2:])
                    latents = vae.encode(video).latent_dist.sample().detach()
                    latents = latents.view(batch_size, frame_size, *latents.shape[1:])
                else:
                    latents = video
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device, dtype=torch.int64)
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            image_only_indicator = torch.zeros(noisy_latents.shape[0:2], dtype=torch.bool, device=noisy_latents.device)

            # print(noisy_latents.shape, timesteps.shape, image_only_indicator.shape)
            noise_pred = idm(noisy_latents, timesteps, image_only_indicator=image_only_indicator).sample
            loss = nn.functional.mse_loss(noise_pred, noise, reduction='none').flatten(1).mean()

            optimizer.zero_grad()
            accelerator.backward(loss)
            optimizer.step()
            
            # Update EMA
            ema_idm.update_parameters(accelerator.unwrap_model(idm))

            progress_bar.set_postfix({"Video loss": loss.item()})
            if accelerator.is_main_process and wandb_cfg.is_wandb:
                wandb.log({"Video loss": loss.item()})

            # image-video joint training
            if accelerator.num_processes > 1:
                joint_flag = torch.tensor(int(np.random.rand() < training_cfg.joint_ratio), device=device)
                torch.distributed.broadcast(joint_flag, src=0)
                do_joint = bool(joint_flag.item())
            else:
                do_joint = np.random.rand() < training_cfg.joint_ratio
            if do_joint:
                try:
                    images = next(image_dataloader_iter)
                except StopIteration:
                    image_dataloader_iter = iter(image_dataloader)
                    images = next(image_dataloader_iter)
                images = images.to(dtype)
                with torch.no_grad():
                    if vae is not None:
                        latents = vae.encode(images).latent_dist.sample().detach()
                        latents = latents.view(batch_size, frame_size, *latents.shape[1:])
                    else:
                        latents = images.view(batch_size, frame_size, *images.shape[1:])
                noise = torch.randn_like(latents)
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device, dtype=torch.int64)
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                image_only_indicator = torch.ones(noisy_latents.shape[0:2], dtype=torch.bool, device=noisy_latents.device)

                # print(noisy_latents.shape, timesteps.shape, image_only_indicator.shape)
                noise_pred = idm(noisy_latents, timesteps, image_only_indicator=image_only_indicator).sample
                loss = nn.functional.mse_loss(noise_pred, noise, reduction='none').flatten(1).mean()

                optimizer.zero_grad()
                accelerator.backward(loss)
                optimizer.step()
                
                # Update EMA
                ema_idm.update_parameters(accelerator.unwrap_model(idm))

                progress_bar.set_postfix({"Image loss": loss.item()})
                if accelerator.is_main_process and wandb_cfg.is_wandb:
                    wandb.log({"Image loss": loss.item()})

        # Visualization and Checkpointing
        if accelerator.is_main_process and (epoch + 1) % training_cfg.save_interval == 0:
            accelerator.save(accelerator.unwrap_model(idm), model_dir / f"vdm_{epoch:04d}.pth")
            accelerator.save(ema_idm.module, model_dir / f"ema_vdm_{epoch:04d}.pth")
        accelerator.wait_for_everyone()
