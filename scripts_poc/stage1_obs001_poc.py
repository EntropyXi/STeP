import os
import json
import time
import math
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omegaconf import OmegaConf

from data import get_dataset
from forward_operator import get_operator
from model import get_model, LatentDiffusionModel
from cores.scheduler import get_diffusion_scheduler, DiffusionPFODE


def compute_metrics(gt_5, pred_5, vis_mask):
    """gt_5, pred_5: (5, 3, 224, 160) tensors or numpy; evaluates center frame index 2 cropped to (201,151)."""
    H, W = vis_mask.shape
    gt = torch.as_tensor(gt_5[2, :, :H, :W], dtype=torch.float64).cpu()
    pr = torch.as_tensor(pred_5[2, :, :H, :W], dtype=torch.float64).cpu()
    vm = torch.from_numpy(vis_mask)
    mm = ~vm

    gt_full = gt.reshape(3, -1)
    pr_full = pr.reshape(3, -1)
    full_rfne = float(torch.linalg.vector_norm(pr_full - gt_full) / (torch.linalg.vector_norm(gt_full) + 1e-12))
    full_z_rfne = float(torch.linalg.vector_norm(pr_full[2] - gt_full[2]) / (torch.linalg.vector_norm(gt_full[2]) + 1e-12))

    gt_miss = gt[:, mm]
    pr_miss = pr[:, mm]
    miss_rfne = float(torch.linalg.vector_norm(pr_miss - gt_miss) / (torch.linalg.vector_norm(gt_miss) + 1e-12))
    miss_z_rfne = float(torch.linalg.vector_norm(pr[2, mm] - gt[2, mm]) / (torch.linalg.vector_norm(gt[2, mm]) + 1e-12))

    obs_rmse = float(torch.sqrt(torch.mean((pr[:, vm] - gt[:, vm]) ** 2)))
    corr = float(np.corrcoef(pr_full.numpy().ravel(), gt_full.numpy().ravel())[0, 1])
    norm_ratio = float(torch.linalg.vector_norm(pr_full) / (torch.linalg.vector_norm(gt_full) + 1e-12))
    return dict(
        full_xyz_rfne=full_rfne,
        full_z_rfne=full_z_rfne,
        missing_xyz_rfne=miss_rfne,
        missing_z_rfne=miss_z_rfne,
        obs_rmse_center=obs_rmse,
        corr=corr,
        norm_ratio=norm_ratio,
    )


class MultiDiffusionVDM(LatentDiffusionModel):
    """Wraps a 5-frame ST-VDM to operate seamlessly over any sequence length T >= 5 via overlapping MultiDiffusion blending."""
    def __init__(self, base_model, T_total, stride=2, vdm_batch=32, center_weight=True):
        super().__init__()
        self.base = base_model
        self.T_total = T_total
        self.vdm_batch = vdm_batch
        # Build window start indices covering [0 .. T_total-1]
        starts = list(range(0, max(1, T_total - 5 + 1), stride))
        if T_total > 5 and starts[-1] != T_total - 5:
            starts.append(T_total - 5)
        self.starts = starts

        if center_weight and T_total > 5:
            w = torch.tensor([0.25, 0.75, 1.0, 0.75, 0.25], dtype=torch.float32)
        else:
            w = torch.ones(5, dtype=torch.float32)
        self.register_buffer("win_w", w.view(1, 5, 1, 1, 1))

        # Precompute coverage weight sum per frame
        wsum = torch.zeros(T_total, dtype=torch.float32)
        for s in self.starts:
            wsum[s:s+5] += w
        self.register_buffer("wsum", wsum.view(1, T_total, 1, 1, 1))

    def parameters(self, recurse=True):
        return self.base.parameters(recurse=recurse)

    def encode(self, x0):
        return self.base.encode(x0)

    def decode(self, z0):
        # z0: (1, T, 2, 56, 40) -> chunked no_grad decode
        B, T = z0.shape[0], z0.shape[1]
        assert B == 1
        chunks = []
        for s in range(0, T, 10):
            zc = z0[0, s:s+10].to(self.base.dtype)
            xc = self.base.vae.decode(zc).sample.to(z0.dtype)
            chunks.append(xc)
        return torch.cat(chunks, dim=0).unsqueeze(0)

    def tweedie(self, z, sigma, c=None):
        # z: (1, T, 2, 56, 40)
        B, T = z.shape[0], z.shape[1]
        assert B == 1 and T == self.T_total
        wins = torch.cat([z[:, s:s+5] for s in self.starts], dim=0)  # (W, 5, 2, 56, 40)
        W = wins.shape[0]
        preds = []
        with torch.no_grad():
            for i in range(0, W, self.vdm_batch):
                wb = wins[i:i+self.vdm_batch]
                sig_b = sigma.expand(wb.shape[0]) if isinstance(sigma, torch.Tensor) and sigma.ndim == 0 else (
                    torch.full((wb.shape[0],), float(sigma), device=z.device, dtype=z.dtype)
                )
                preds.append(self.base.tweedie(wb, sig_b))
        preds = torch.cat(preds, dim=0)  # (W, 5, 2, 56, 40)
        out = torch.zeros_like(z)
        win_w = self.win_w.to(z.device, z.dtype)
        for idx, s in enumerate(self.starts):
            out[:, s:s+5] += preds[idx:idx+1] * win_w
        out = out / self.wsum.to(z.device, z.dtype)
        return out


class SequenceStationOperator:
    """Chunked exact VAE gradient over T_total frames with configurable clipping & station count rescaling."""
    def __init__(self, base_model, op, grad_mode="clamp1", grad_clip=1.0, loss_scale=1.0, vae_chunk=5):
        self.base = base_model
        self.op = op
        self.grad_mode = grad_mode   # 'clamp1' | 'rms_clip' | 'none'
        self.grad_clip = grad_clip
        self.loss_scale = loss_scale
        self.vae_chunk = vae_chunk

    def loss_and_grad(self, z_seq, y_obs_seq):
        # z_seq: (1, T, 2, 56, 40), y_obs_seq: (1, T, 3, K)
        T = z_seq.shape[1]
        grad_accum = torch.zeros_like(z_seq)
        total_loss = 0.0
        for s in range(0, T, self.vae_chunk):
            zc = z_seq[0, s:s+self.vae_chunk].detach().requires_grad_(True)
            dec = self.base.vae.decode(zc.to(self.base.dtype)).sample.float()
            pred_obs = self.op(dec)  # (ch, 3, K)
            loss_c = self.loss_scale * ((pred_obs - y_obs_seq[0, s:s+self.vae_chunk]) ** 2).sum()
            gc = torch.autograd.grad(loss_c, zc)[0].to(z_seq.dtype)
            grad_accum[0, s:s+self.vae_chunk] = gc
            total_loss += float(loss_c.detach())
        if self.grad_mode == "clamp1":
            grad_accum = torch.clamp(grad_accum, -1.0, 1.0)
        elif self.grad_mode == "rms_clip":
            # preserve exact gradient direction while capping peak RMS explosion
            rms = torch.sqrt(torch.mean(grad_accum ** 2) + 1e-12)
            if rms > self.grad_clip:
                grad_accum = grad_accum * (self.grad_clip / rms)
        elif self.grad_mode == "none":
            pass
        return grad_accum, total_loss


def run_daps(model_wrap, seq_op, z_init, y_obs_seq, anneal_steps=20, ode_steps=20,
             mcmc_steps=53, tau=0.03, lr=6e-4, lr_min_ratio=0.011, momentum=0.83,
             sigma_max=100.0, sigma_min=0.01, prior_sigma_min=0.01, mc_algo="hmc",
             final_proj_steps=0, final_proj_lr=1e-2, verbose=True):
    anneal_sched = get_diffusion_scheduler(name="edm", num_steps=anneal_steps, sigma_max=sigma_max, sigma_min=sigma_min, timestep="poly-7")
    zt = z_init.clone().detach()

    p = 1.0
    t0_all = time.time()
    for step in range(anneal_sched.num_steps - 1):
        sigma = float(anneal_sched.sigma_steps[step])
        # 1. Reverse PF-ODE
        with torch.no_grad():
            diff_sched = get_diffusion_scheduler(name="edm", num_steps=ode_steps, sigma_max=sigma, sigma_min=1e-5, timestep="poly-7")
            pfode = DiffusionPFODE(model_wrap, diff_sched, "euler")
            z0hat = pfode.sample(zt)

        # 2. MCMC Langevin / HMC / Adam-Langevin
        ratio = step / anneal_sched.num_steps
        cur_lr = lr * (1.0 + ratio * (lr_min_ratio - 1.0))
        x = z0hat.clone().detach()
        vel = torch.randn_like(x) if mc_algo == "hmc" else None
        last_loss = 0.0
        for m in range(mcmc_steps):
            data_grad, last_loss = seq_op.loss_and_grad(x, y_obs_seq)
            data_term = -data_grad / (tau ** 2)
            xt_term = (zt - x) / (sigma ** 2)
            with torch.no_grad():
                prior_term = model_wrap.score(x, torch.tensor(prior_sigma_min, device=x.device))
            cur_score = data_term + xt_term + prior_term
            eps = torch.randn_like(x)
            if mc_algo == "hmc":
                ss = math.sqrt(cur_lr)
                vel = momentum * vel + ss * cur_score + math.sqrt(2.0 * (1.0 - momentum)) * eps
                x = x + vel * ss
            elif mc_algo == "langevin":
                x = x + cur_lr * cur_score + math.sqrt(2.0 * cur_lr) * eps
            if torch.isnan(x).any():
                print(f"[WARN] NaN at step={step}, m={m}!")
                x = z0hat.clone().detach()
                break

        z0y = x.detach()
        if step != anneal_sched.num_steps - 1:
            zt = z0y + torch.randn_like(z0y) * float(anneal_sched.sigma_steps[step + 1])
        else:
            zt = z0y

        if verbose and (step % max(1, (anneal_sched.num_steps - 1) // 5) == 0 or step == anneal_sched.num_steps - 2):
            obs_n = y_obs_seq.numel()
            rmse_est = math.sqrt(last_loss / (seq_op.loss_scale * obs_n + 1e-12))
            print(f"  [step {step:2d}/{anneal_sched.num_steps-1}] sig={sigma:6.3f} lr={cur_lr:.2e} obs_rmse={rmse_est:.4f} elapsed={time.time()-t0_all:.1f}s", flush=True)

    # Optional final low-noise latent projection keeping strong prior + tight station fit
    if final_proj_steps > 0:
        z_anchor = zt.clone().detach()
        z_opt = zt.clone().detach()
        m_adam = torch.zeros_like(z_opt)
        v_adam = torch.zeros_like(z_opt)
        for k in range(1, final_proj_steps + 1):
            dg, ll = seq_op.loss_and_grad(z_opt, y_obs_seq)
            with torch.no_grad():
                pg = model_wrap.score(z_opt, torch.tensor(prior_sigma_min, device=z_opt.device))
            # MAP gradient descent on loss/(2*tau^2) + ||z-z_anchor||^2/(2*0.1^2) - log p(z)
            g = dg / (tau ** 2) + (z_opt - z_anchor) / (0.1 ** 2) - 0.5 * pg
            # Adam update
            b1, b2, eps_a = 0.9, 0.999, 1e-8
            m_adam = b1 * m_adam + (1 - b1) * g
            v_adam = b2 * v_adam + (1 - b2) * (g ** 2)
            mh = m_adam / (1 - b1 ** k)
            vh = v_adam / (1 - b2 ** k)
            z_opt = z_opt - final_proj_lr * mh / (vh.sqrt() + eps_a)
        zt = z_opt.detach()

    with torch.no_grad():
        x_out = model_wrap.decode(zt)
    return x_out, zt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "single", "multidiff"], required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--event", default="S1.GUYJ")
    parser.add_argument("--frames", nargs="+", type=int, default=[10, 25, 38, 98])
    parser.add_argument("--t_start", type=int, default=0)   # 0-based frame start for multidiff
    parser.add_argument("--t_len", type=int, default=45)    # length for multidiff
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--vae_chunk", type=int, default=5)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--anneal", type=int, default=20)
    parser.add_argument("--ode_steps", type=int, default=20)
    parser.add_argument("--mcmc", type=int, default=53)
    parser.add_argument("--tau", type=float, default=0.03)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--loss_scale", type=float, default=1.0)
    parser.add_argument("--grad_mode", default="clamp1")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--sigma_max", type=float, default=100.0)
    parser.add_argument("--final_proj_steps", type=int, default=0)
    parser.add_argument("--final_proj_lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--save_npz", default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = OmegaConf.load("configs/task/finegrid.yaml")
    base_model = get_model(**OmegaConf.to_container(cfg.diffusion_wrapper, resolve=True))
    base_model.eval()
    op = get_operator(
        name="finegrid",
        mask_path="exps/finegrid_recon_obs001/fixed_mask_obs001.npz",
        height=201, width=151, num_visible=31, sigma=0.0,
    )
    ds = get_dataset(name="finegrid_video", root=cfg.dataset.root, split=args.split, frames=5)
    vis_mask = op.mask

    ev_pos = ds.event_names.index(args.event)
    sid = ds.event_ids[ev_pos]
    fields = ds._get_fields()  # (N_ev, 100, 201, 151, 3)

    if args.mode in ("smoke", "single"):
        results = []
        for f1 in args.frames:
            win_idx = ds.window_index_for(args.event, f1)
            gt_vid = ds[win_idx].unsqueeze(0).cuda()  # (1, 5, 3, 224, 160)
            y_obs = op.measure(gt_vid)              # (1, 5, 3, 31)
            mwrap = MultiDiffusionVDM(base_model, T_total=5, stride=1, center_weight=False).cuda()
            seq_op = SequenceStationOperator(base_model, op, grad_mode=args.grad_mode, grad_clip=args.grad_clip, loss_scale=args.loss_scale, vae_chunk=5)

            preds = []
            sample_metrics = []
            for s_i in range(args.num_samples):
                z_init = torch.randn(1, 5, 2, 56, 40, device="cuda") * args.sigma_max
                pred_vid, _ = run_daps(
                    mwrap, seq_op, z_init, y_obs,
                    anneal_steps=args.anneal, ode_steps=args.ode_steps, mcmc_steps=args.mcmc,
                    tau=args.tau, lr=args.lr, sigma_max=args.sigma_max,
                    final_proj_steps=args.final_proj_steps, final_proj_lr=args.final_proj_lr,
                )
                m = compute_metrics(gt_vid[0], pred_vid[0], vis_mask)
                preds.append(pred_vid[0].cpu())
                sample_metrics.append(m)
                print(f"[single f={f1} s={s_i}] RFNE={m['full_xyz_rfne']:.4f}, obs_rmse={m['obs_rmse_center']:.4f}, corr={m['corr']:+.4f}, nr={m['norm_ratio']:.3f}")

            rec = dict(frame=f1, win_idx=win_idx, sample_metrics=sample_metrics)
            if args.num_samples > 1:
                mmse_pred = torch.stack(preds, dim=0).mean(dim=0)
                mm = compute_metrics(gt_vid[0], mmse_pred, vis_mask)
                best_idx = int(np.argmin([m["obs_rmse_center"] for m in sample_metrics]))
                rec["mmse_metrics"] = mm
                rec["best_obs_metrics"] = sample_metrics[best_idx]
                print(f"  => MMSE({args.num_samples}) RFNE={mm['full_xyz_rfne']:.4f}, corr={mm['corr']:+.4f}, nr={mm['norm_ratio']:.3f} | BestObs RFNE={sample_metrics[best_idx]['full_xyz_rfne']:.4f}")
            results.append(rec)

    elif args.mode == "multidiff":
        # Load raw continuous sequence [t_start : t_start + t_len]
        raw = np.array(fields[sid, args.t_start:args.t_start + args.t_len], dtype=np.float32, copy=True)
        arr = raw.transpose(0, 3, 1, 2) / ds.scale  # (T, 3, 201, 151)
        gt_seq = ds._pad_and_check(arr, f"{args.event}").unsqueeze(0).cuda()  # (1, T, 3, 224, 160)
        y_obs = op.measure(gt_seq)  # (1, T, 3, 31)

        mwrap = MultiDiffusionVDM(base_model, T_total=args.t_len, stride=args.stride, vdm_batch=32, center_weight=True).cuda()
        seq_op = SequenceStationOperator(base_model, op, grad_mode=args.grad_mode, grad_clip=args.grad_clip, loss_scale=args.loss_scale, vae_chunk=args.vae_chunk)

        preds = []
        per_sample_frames = []
        for s_i in range(args.num_samples):
            z_init = torch.randn(1, args.t_len, 2, 56, 40, device="cuda") * args.sigma_max
            pred_seq, _ = run_daps(
                mwrap, seq_op, z_init, y_obs,
                anneal_steps=args.anneal, ode_steps=args.ode_steps, mcmc_steps=args.mcmc,
                tau=args.tau, lr=args.lr, sigma_max=args.sigma_max,
                final_proj_steps=args.final_proj_steps, final_proj_lr=args.final_proj_lr,
            )
            preds.append(pred_seq[0].cpu())
            f_mets = []
            for f1 in args.frames:
                t_rel = (f1 - 1) - args.t_start
                if 2 <= t_rel <= args.t_len - 3:
                    # Pass 5-frame slice centered at t_rel to compute_metrics
                    m = compute_metrics(gt_seq[0, t_rel-2:t_rel+3], pred_seq[0, t_rel-2:t_rel+3], vis_mask)
                    m["frame"] = f1
                    f_mets.append(m)
                    print(f"[multidiff s={s_i} f={f1}] RFNE={m['full_xyz_rfne']:.4f}, obs_rmse={m['obs_rmse_center']:.4f}, corr={m['corr']:+.4f}, nr={m['norm_ratio']:.3f}")
            per_sample_frames.append(f_mets)

        results = dict(per_sample_frames=per_sample_frames)
        if args.num_samples > 1:
            mmse_seq = torch.stack(preds, dim=0).mean(dim=0)
            mmse_list = []
            for f1 in args.frames:
                t_rel = (f1 - 1) - args.t_start
                if 2 <= t_rel <= args.t_len - 3:
                    mm = compute_metrics(gt_seq[0, t_rel-2:t_rel+3], mmse_seq[t_rel-2:t_rel+3], vis_mask)
                    mm["frame"] = f1
                    mmse_list.append(mm)
                    print(f"  => MMSE({args.num_samples}) f={f1}: RFNE={mm['full_xyz_rfne']:.4f}, corr={mm['corr']:+.4f}, nr={mm['norm_ratio']:.3f}")
            results["mmse_frames"] = mmse_list

    if args.save_npz:
        Path(args.save_npz).parent.mkdir(parents=True, exist_ok=True)
        save_dict = {}
        H, W = vis_mask.shape
        if args.mode == "multidiff":
            mean_seq = torch.stack(preds, dim=0).mean(dim=0)  # (T, 3, 224, 160)
            for f1 in args.frames:
                t_rel = (f1 - 1) - args.t_start
                if 2 <= t_rel <= args.t_len - 3:
                    save_dict[f"gt_{f1}"] = gt_seq[0, t_rel, :, :H, :W].cpu().numpy()
                    save_dict[f"pred_{f1}"] = mean_seq[t_rel, :, :H, :W].cpu().numpy()
        np.savez(args.save_npz, **save_dict)
        print(f"Saved npz: {args.save_npz}")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(dict(args=vars(args), results=results), f, indent=2)
    print(f"Saved: {args.out_json}")

if __name__ == "__main__":
    main()
