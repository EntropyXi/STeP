import numpy as np
import torch
import torch.nn as nn
import tqdm
from diffusers import DDPMScheduler

from .base import register_sampler
from .daps import Trajectory


@register_sampler('ddim_dps')
class DDIMDPSSampler(nn.Module):
    """VP DDIM-DPS posterior sampler backpropagating observation gradients through the diffusion UNet."""

    def __init__(
        self,
        num_steps=500,
        eta=1.0,
        zeta=2.5,
        grad_clip_norm=1.0,
        obs_scale_power=0.0,
        ref_obs_rms=1.2949,
        time_travel_steps=1,
        time_travel_t_min=200,
        time_travel_t_max=750,
    ):
        super().__init__()
        if num_steps < 1:
            raise ValueError(f"Expected num_steps >= 1, got {num_steps}")
        if not 0.0 <= eta <= 1.0:
            raise ValueError(f"Expected eta in [0, 1], got {eta}")
        if zeta <= 0:
            raise ValueError(f"Expected zeta > 0, got {zeta}")
        if grad_clip_norm is not None and grad_clip_norm <= 0:
            raise ValueError(f"Expected grad_clip_norm > 0 or None, got {grad_clip_norm}")
        if ref_obs_rms <= 0:
            raise ValueError(f"Expected ref_obs_rms > 0, got {ref_obs_rms}")
        if time_travel_steps < 1:
            raise ValueError(f"Expected time_travel_steps >= 1, got {time_travel_steps}")
        self.num_steps = int(num_steps)
        self.eta = float(eta)
        self.zeta = float(zeta)
        self.grad_clip_norm = None if grad_clip_norm is None else float(grad_clip_norm)
        self.obs_scale_power = float(obs_scale_power)
        self.ref_obs_rms = float(ref_obs_rms)
        self.time_travel_steps = int(time_travel_steps)
        self.time_travel_t_min = int(time_travel_t_min)
        self.time_travel_t_max = int(time_travel_t_max)

    def get_start(self, ref):
        """Return initial standard-Gaussian sample for VP DDIM reverse diffusion."""
        return ref

    def _effective_zeta(self, measurement):
        if self.obs_scale_power == 0.0:
            return self.zeta
        obs_rms = float(measurement.pow(2).mean().sqrt().item())
        if obs_rms <= 0.0:
            raise ValueError(f"Cannot scale zeta by non-positive observation RMS: {obs_rms}")
        return self.zeta * (obs_rms / self.ref_obs_rms) ** self.obs_scale_power

    def _step_dps(self, model, x, t, ab_t, ab_prev, operator, measurement, zeta_eff, ind, add_noise):
        x_in = x.detach().requires_grad_(True)
        t_tensor = torch.full((x_in.shape[0],), t, device=x.device, dtype=torch.long)
        eps = model.vdm(x_in, t_tensor, image_only_indicator=ind).sample
        x0_pred = (x_in - (1.0 - ab_t).sqrt() * eps) / ab_t.sqrt()
        decoded = model.decode(x0_pred)
        norm_err = (operator(decoded.float()) - measurement).pow(2).sum().sqrt()
        grad = torch.autograd.grad(norm_err, x_in)[0].detach()
        if self.grad_clip_norm is not None:
            grad_norm = grad.norm()
            if grad_norm > self.grad_clip_norm:
                grad = grad * (self.grad_clip_norm / grad_norm)

        sigma_t = (
            self.eta * (((1.0 - ab_prev) / (1.0 - ab_t)) * (1.0 - ab_t / ab_prev)).sqrt()
            if add_noise
            else torch.tensor(0.0, device=x.device)
        )
        dir_xt = (1.0 - ab_prev - sigma_t ** 2).clamp(min=0.0).sqrt() * eps.detach()
        noise = torch.randn_like(x) if (self.eta > 0.0 and add_noise) else 0.0
        x_prev = (ab_prev.sqrt() * x0_pred.detach() + dir_xt + sigma_t * noise - zeta_eff * grad).detach()
        return x_prev, decoded.detach()

    def sample(self, model, x_start, operator, measurement, evaluator=None, record=False, verbose=False, **kwargs):
        if record:
            self.trajectory = Trajectory()
        device = x_start.device
        sched = model.scheduler
        ddpm = DDPMScheduler(
            num_train_timesteps=sched.num_steps,
            beta_start=sched.beta_min / sched.num_steps,
            beta_end=sched.beta_max / sched.num_steps,
            beta_schedule=sched.beta_type,
            clip_sample=False,
        )
        alphas_cumprod = ddpm.alphas_cumprod.to(device)
        ts = [int(round(v)) for v in np.linspace(sched.num_steps - 1, 0, self.num_steps)]
        zeta_eff = self._effective_zeta(measurement)
        ind = torch.zeros(x_start.shape[:2], dtype=torch.bool, device=device)

        x = x_start
        pbar = tqdm.trange(len(ts)) if verbose else range(len(ts))
        for idx_t in pbar:
            t = ts[idx_t]
            t_prev = ts[idx_t + 1] if idx_t + 1 < len(ts) else -1
            ab_t = alphas_cumprod[t]
            ab_prev = alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
            n_rep = (
                self.time_travel_steps
                if (t_prev >= 0 and self.time_travel_t_min <= t <= self.time_travel_t_max)
                else 1
            )
            for rep in range(n_rep):
                x_prev, decoded = self._step_dps(
                    model, x, t, ab_t, ab_prev, operator, measurement, zeta_eff, ind, add_noise=(t_prev >= 0)
                )
                if rep < n_rep - 1:
                    ratio_alpha = ab_t / ab_prev
                    x = (ratio_alpha.sqrt() * x_prev + (1.0 - ratio_alpha).sqrt() * torch.randn_like(x_prev)).detach()
                else:
                    x = x_prev

            if verbose and evaluator and 'gt' in kwargs and ((idx_t + 1) % 50 == 0 or idx_t + 1 == len(ts)):
                with torch.no_grad():
                    metrics = evaluator(kwargs['gt'], measurement, decoded)
                main_name = evaluator.main_eval_fn_name
                pbar.set_postfix({main_name: f"{metrics[main_name].item():.4f}", 'zeta': f"{zeta_eff:.3f}"})
            if record:
                with torch.no_grad():
                    self.trajectory.add_tensor('xt', model.decode(x))
                    self.trajectory.add_tensor('x0hat', decoded)

        return model.decode(x)

    def summary(self):
        print('+' * 50)
        print('DDIM-DPS Sampler Summary')
        print('+' * 50)
        print(f"Num Steps         : {self.num_steps}")
        print(f"DDIM Eta          : {self.eta}")
        print(f"Zeta              : {self.zeta}")
        print(f"Grad Clip Norm    : {self.grad_clip_norm}")
        print(f"Obs Scale Power   : {self.obs_scale_power}")
        print(f"Ref Obs RMS       : {self.ref_obs_rms}")
        print(f"Time-Travel Steps : {self.time_travel_steps} ({self.time_travel_t_min}..{self.time_travel_t_max})")
        print('+' * 50)
