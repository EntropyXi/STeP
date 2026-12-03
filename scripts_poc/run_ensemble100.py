import os
import sys
import json
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from omegaconf import OmegaConf

from data import get_dataset
from forward_operator import get_operator
from forward_operator.latent_wrapper import LatentWrapper
from model import get_model
from sampler import get_sampler


class ChunkedLatentWrapper(LatentWrapper):
    """Exact LatentWrapper math with sample-chunked VAE decoding/grad to keep VRAM <= ~13 GiB for large batches."""
    def __init__(self, op, model, vae_chunk=2):
        super().__init__(op, model)
        self.vae_chunk = vae_chunk

    def gradient(self, pred, observation, return_loss=False):
        B = pred.shape[0]
        grads = []
        losses = []
        for s in range(0, B, self.vae_chunk):
            pred_sub = pred[s:s + self.vae_chunk].clone().detach().requires_grad_(True)
            obs_sub = observation[s:s + self.vae_chunk]
            decoded = self.model.decode(pred_sub)
            loss_sub = self.op.loss(decoded.float(), obs_sub)  # (sub,)
            g_sub = torch.autograd.grad(loss_sub.sum(), pred_sub)[0].to(pred.dtype)
            grads.append(torch.clamp(g_sub, -1.0, 1.0))
            losses.append(loss_sub.detach())
        pred_grad = torch.cat(grads, dim=0)
        total_loss = torch.cat(losses, dim=0).sum()
        if return_loss:
            return pred_grad, total_loss
        return pred_grad


def chunked_decode(model, z, vae_chunk=2):
    outs = []
    with torch.no_grad():
        for s in range(0, z.shape[0], vae_chunk):
            outs.append(model.decode(z[s:s + vae_chunk]))
    return torch.cat(outs, dim=0)


def sample_batch(model, sampler, op, y_single, z_start, vae_chunk=2, gt_single=None):
    """Runs exact LatentDAPS loop with ChunkedLatentWrapper and chunked decode."""
    B = z_start.shape[0]
    y_batch = y_single.expand(B, *y_single.shape[1:])
    wrapped_op = ChunkedLatentWrapper(op, model, vae_chunk=vae_chunk)
    anneal = sampler.annealing_scheduler
    diff_cfg = dict(sampler.diffusion_scheduler_config)
    mcmc = sampler.mcmc_sampler

    from cores.scheduler import get_diffusion_scheduler, DiffusionPFODE

    zt = z_start
    for step in range(anneal.num_steps - 1):
        sigma = anneal.sigma_steps[step]
        with torch.no_grad():
            diff_sched = get_diffusion_scheduler(**diff_cfg, sigma_max=sigma)
            pfode = DiffusionPFODE(model, diff_sched, "euler")
            z0hat = pfode.sample(zt)

        # MCMC Langevin / HMC using exact MCMCSampler.sample on wrapped_op
        z0y = mcmc.sample(zt, model, z0hat, wrapped_op, y_batch, sigma, step / anneal.num_steps)

        if step != anneal.num_steps - 1:
            zt = z0y + torch.randn_like(z0y) * anneal.sigma_steps[step + 1]
        else:
            zt = z0y

    return chunked_decode(model, zt, vae_chunk=vae_chunk)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed_start", type=int, default=220)
    parser.add_argument("--seed_end", type=int, default=320)   # exclusive
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--vae_chunk", type=int, default=2)
    parser.add_argument("--test_idx", type=int, default=205)   # S1.HAZ frame 16 (t=60s)
    parser.add_argument("--out_dir", default="exps/finegrid_ensemble100_haz60_obs1")
    parser.add_argument("--mask_path", default=None)
    parser.add_argument("--num_visible", type=int, default=None)
    parser.add_argument("--init_only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    members_dir = out_dir / "members"
    members_dir.mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load("configs/task/finegrid.yaml")
    if args.mask_path is not None:
        cfg.forward_operator.mask_path = args.mask_path
    if args.num_visible is not None:
        cfg.forward_operator.num_visible = int(args.num_visible)
    if args.init_only:
        ds = get_dataset(**OmegaConf.to_container(cfg.dataset, resolve=True))
        op = get_operator(**OmegaConf.to_container(cfg.forward_operator, resolve=True))
        scale = float(ds.scale)
        H, W = op.height, op.width
        center_offset = int(cfg.evaluator.center_offset)
        gt_vid = ds[args.test_idx].unsqueeze(0)
        geom = np.load("/data2/user/zzx/datasets/finegrid_xyz_frames100_v1/geometry.npz")
        gt_phys = (gt_vid[0, center_offset, :, :H, :W].numpy() * scale).astype(np.float32)
        np.savez_compressed(
            out_dir / "reference.npz",
            truth_xyz=gt_phys,
            visible_mask=op.mask,
            x=geom["x"],
            y=geom["y"],
            scale=np.float64(scale),
            test_idx=np.int64(args.test_idx),
            source="S1.HAZ",
            frame_1based=np.int64(16),
            time_s=np.float64(60.0),
        )
        print(f"Initialized {out_dir / 'reference.npz'}: visible={int(op.mask.sum())}, shape={gt_phys.shape}", flush=True)
        return
    model = get_model(**OmegaConf.to_container(cfg.diffusion_wrapper, resolve=True))
    model.eval()
    ds = get_dataset(**OmegaConf.to_container(cfg.dataset, resolve=True))
    op = get_operator(**OmegaConf.to_container(cfg.forward_operator, resolve=True))
    sampler = get_sampler(**OmegaConf.to_container(cfg.sampler, resolve=True))

    scale = float(ds.scale)
    H, W = op.height, op.width
    center_offset = int(cfg.evaluator.center_offset)

    gt_vid = ds[args.test_idx].unsqueeze(0).cuda()  # (1, 5, 3, 224, 160)
    y_obs = op.measure(gt_vid)                      # (1, 5, 3, 304)

    # Save shared ground truth & mask once safely
    ref_path = out_dir / "reference.npz"
    if not ref_path.exists():
        geom = np.load("/data2/user/zzx/datasets/finegrid_xyz_frames100_v1/geometry.npz")
        gt_phys = (gt_vid[0, center_offset, :, :H, :W].cpu().numpy() * scale).astype(np.float32)
        np.savez_compressed(
            ref_path,
            truth_xyz=gt_phys,
            visible_mask=op.mask,
            x=geom["x"],
            y=geom["y"],
            scale=np.float64(scale),
            test_idx=np.int64(args.test_idx),
            source="S1.HAZ",
            frame_1based=np.int64(16),
            time_s=np.float64(60.0),
        )

    if args.smoke:
        sampler.annealing_scheduler.sigma_steps = sampler.annealing_scheduler.sigma_steps[:3]
        sampler.annealing_scheduler.num_steps = 3
        sampler.mcmc_sampler.num_steps = 5

    seeds = list(range(args.seed_start, args.seed_end))
    pending = [s for s in seeds if not (members_dir / f"member_{s:04d}.npz").exists()]
    print(f"Total seeds [{args.seed_start}..{args.seed_end}): {len(seeds)}, pending: {len(pending)}, batch_size={args.batch_size}, vae_chunk={args.vae_chunk}", flush=True)

    gt_c = gt_vid[0, center_offset, :, :H, :W].cpu().double()
    mm = torch.from_numpy(~op.mask)
    vm = torch.from_numpy(op.mask)

    for b0 in range(0, len(pending), args.batch_size):
        batch_seeds = pending[b0:b0 + args.batch_size]
        B = len(batch_seeds)
        t0 = time.time()

        # Generate deterministic independent z_start per seed
        z_starts = []
        for s in batch_seeds:
            g = torch.Generator(device="cuda").manual_seed(s)
            z_starts.append(
                torch.randn(1, *model.get_latent_shape(), device="cuda", generator=g) * sampler.annealing_scheduler.sigma_max
            )
        z_start = torch.cat(z_starts, dim=0)

        # Deterministic batch RNG state based on first seed in batch
        torch.manual_seed(batch_seeds[0] * 10007)
        torch.cuda.manual_seed_all(batch_seeds[0] * 10007)

        preds = sample_batch(model, sampler, op, y_obs, z_start, vae_chunk=args.vae_chunk)  # (B, 5, 3, 224, 160)
        dt = time.time() - t0
        mem_gb = torch.cuda.max_memory_allocated() / 1024**3

        for idx_in_b, s in enumerate(batch_seeds):
            pr_norm = preds[idx_in_b, center_offset, :, :H, :W].detach().cpu()
            pr_double = pr_norm.double()
            miss_rfne = float(torch.linalg.vector_norm(pr_double[:, mm] - gt_c[:, mm]) / torch.linalg.vector_norm(gt_c[:, mm]))
            full_rfne = float(torch.linalg.vector_norm(pr_double - gt_c) / torch.linalg.vector_norm(gt_c))
            obs_rmse = float(torch.sqrt(torch.mean((pr_double[:, vm] - gt_c[:, vm]) ** 2)))
            pr_phys = (pr_norm.numpy() * scale).astype(np.float32)

            if not args.smoke:
                tmp_path = members_dir / f".tmp_member_{s:04d}.npz"
                final_path = members_dir / f"member_{s:04d}.npz"
                np.savez_compressed(
                    tmp_path,
                    xyz=pr_phys,
                    seed=np.int64(s),
                    missing_xyz_relative_l2=np.float64(miss_rfne),
                    full_xyz_relative_l2=np.float64(full_rfne),
                    obs_rmse_normalized=np.float64(obs_rmse),
                )
                os.replace(tmp_path, final_path)
            print(f"  [seed={s:04d}] miss_RFNE={miss_rfne:.4f}, full_RFNE={full_rfne:.4f}, obs_rmse={obs_rmse:.4f}", flush=True)

        print(f"Batch {batch_seeds[0]}..{batch_seeds[-1]} ({B} samples) done in {dt:.1f}s ({dt/B:.1f}s/sample), peak_VRAM={mem_gb:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
