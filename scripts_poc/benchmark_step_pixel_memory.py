"""Measure the real STeP training loops on a single GPU in a short run."""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import torch
import diffusers
from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', choices=('idm', 'vdm'), required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--idm-checkpoint', required=True)
    parser.add_argument('--batches', type=int, default=3)
    args = parser.parse_args()
    sys.path.insert(0, args.repo)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / 'models'
    model_dir.mkdir(exist_ok=True)
    checkpoint_link = model_dir / Path(args.idm_checkpoint).name
    if not checkpoint_link.exists():
        checkpoint_link.symlink_to(Path(args.idm_checkpoint).resolve(strict=True))

    cfg = OmegaConf.load(args.config)
    cfg.target_dir = str(output_dir)
    settings = cfg.diffusion.pre_training if args.stage == 'idm' else cfg.diffusion.joint_training
    configured_num_epochs = settings.num_epochs
    settings.num_epochs = 1
    settings.save_interval = 1000
    # Exercise the extra image optimizer update after every video batch.
    if args.stage == 'vdm':
        settings.joint_ratio = 1.0
    module = importlib.import_module('training.train_' + args.stage)
    original_loader = module.DataLoader
    original_load = torch.load

    def load_for_benchmark(*load_args, **load_kwargs):
        model = original_load(*load_args, **load_kwargs)
        if isinstance(model, torch.nn.Module) and hasattr(model, 'disable_gradient_checkpointing'):
            if settings.gradient_checkpointing:
                model.enable_gradient_checkpointing()
            else:
                model.disable_gradient_checkpointing()
        return model

    # Full-module checkpoints retain flags from the training run that saved them.
    torch.load = load_for_benchmark

    def short_loader(*loader_args, **loader_kwargs):
        dataset = loader_args[0]
        sample_count = loader_kwargs['batch_size'] * args.batches
        subset = torch.utils.data.Subset(dataset, range(sample_count))
        return original_loader(subset, *loader_args[1:], **loader_kwargs)

    module.DataLoader = short_loader
    original_update = module.AveragedModel.update_parameters
    steps = []
    step_start = time.perf_counter()

    def measured_update(ema, model):
        nonlocal step_start
        checkpoint_blocks = [m for m in model.modules() if hasattr(m, 'gradient_checkpointing')]
        if not checkpoint_blocks or any(m.gradient_checkpointing != settings.gradient_checkpointing for m in checkpoint_blocks):
            raise RuntimeError('Actual gradient checkpointing flags do not match the requested configuration')
        original_update(ema, model)
        torch.cuda.synchronize()
        now = time.perf_counter()
        entry = dict(
            update=len(steps) + 1,
            seconds=now - step_start,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            checkpoint_blocks=len(checkpoint_blocks),
            checkpoint_blocks_enabled=sum(bool(m.gradient_checkpointing) for m in checkpoint_blocks),
        )
        steps.append(entry)
        print('MEMORY_UPDATE ' + json.dumps(entry), flush=True)
        step_start = now

    module.AveragedModel.update_parameters = measured_update
    torch.manual_seed(42)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = dict(stage=args.stage, batch_size=settings.batch_size, frames=cfg.dataset.video.frames,
                  configured_num_epochs=configured_num_epochs,
                  gradient_checkpointing=settings.gradient_checkpointing, dtype='float32',
                  torch_version=torch.__version__, diffusers_version=diffusers.__version__,
                  gpu=torch.cuda.get_device_name(), batches=args.batches,
                  forced_image_update_after_video=args.stage == 'vdm', status='running')
    try:
        getattr(module, 'train_' + args.stage)(cfg)
        torch.cuda.synchronize()
        result['status'] = 'passed'
    except torch.cuda.OutOfMemoryError as exc:
        result['status'] = 'out_of_memory'
        result['error'] = str(exc)
    except Exception as exc:
        result['status'] = 'failed'
        result['error'] = str(exc)
        raise
    finally:
        result.update(
            seconds=time.perf_counter() - started,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            optimizer_updates=len(steps), updates=steps,
            total_device_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
        )
        (output_dir / (args.stage + '_memory.json')).write_text(json.dumps(result, indent=2) + '\n')
        print('MEMORY_RESULT ' + json.dumps(result), flush=True)
    if result['status'] != 'passed':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
