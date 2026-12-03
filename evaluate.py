import warnings
import torch
from piq import psnr, ssim, LPIPS

__EVALUATOR__ = {}


def register_evaluator(name: str):
    def wrapper(cls):
        if __EVALUATOR__.get(name, None):
            if __EVALUATOR__[name] != cls:
                warnings.warn(f"Name {name} is already registered!", UserWarning)
        __EVALUATOR__[name] = cls
        cls.name = name
        return cls

    return wrapper


def get_evaluator(name: str, **kwargs):
    if __EVALUATOR__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __EVALUATOR__[name](**kwargs)


@register_evaluator('mri')
class MRIEvaluator:
    def __init__(self, op):
        self.main_eval_fn_name = 'psnr'
        self.op = op
    
    def norm(self, x):
        return (x - x.min()) / (x.max() - x.min())
    
    def __call__(self, x, y, xhat):
        # compute psnr between x and xhat
        psnr_score = psnr(self.norm(x[0]), self.norm(xhat[0]), data_range=1.0)
        ssim_score = ssim(self.norm(x[0]), self.norm(xhat[0]), data_range=1.0)
        return {'psnr': psnr_score, 'ssim': ssim_score}
    


@register_evaluator('blackhole')
class BlackholeEvaluator:
    def __init__(self, op):
        self.main_eval_fn_name = 'chisq'
        self.op = op
    
    def __call__(self, x, y, xhat):
        results = self.op.evaluate_chisq(xhat, y, chi_sq_list=['cphase', 'logcamp'], normalize=True)
        # take the maximum value of chi-squared statistics
        metrics = torch.max(results['cphase'], results['logcamp'])
        return {self.main_eval_fn_name: metrics}
@register_evaluator('finegrid')
class FineGridEvaluator:
    def __init__(self, op, normalizer_path, center_offset=2):
        import json
        from pathlib import Path
        import numpy as np
        self.main_eval_fn_name = 'missing_xyz_relative_l2'
        self.op = op
        self.center_offset = center_offset
        normalizer = json.loads(Path(normalizer_path).read_text(encoding='utf-8'))
        self.scale = float(normalizer['scale'])
        if normalizer.get('method') != 'training_xyz_rms' or not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError(f'Invalid finegrid normalizer at {normalizer_path}')
        self.missing_mask = torch.from_numpy(~op.mask)

    def __call__(self, x, y, xhat):
        if not (torch.isfinite(x).all() and torch.isfinite(y).all() and torch.isfinite(xhat).all()):
            raise FloatingPointError('Non-finite values encountered in FineGridEvaluator')
        gt_center = x[0, self.center_offset, :, :self.op.height, :self.op.width].double()
        est_center = xhat[0, self.center_offset, :, :self.op.height, :self.op.width].double()
        missing = self.missing_mask.to(x.device)

        gt_xyz_miss = gt_center[:, missing]
        gt_xyz_norm = torch.linalg.vector_norm(gt_xyz_miss)
        if gt_xyz_norm == 0:
            raise ValueError('Ground-truth missing-node XYZ norm is zero')
        xyz_rel_l2 = torch.linalg.vector_norm(est_center[:, missing] - gt_xyz_miss) / gt_xyz_norm

        gt_z_miss = gt_center[2, missing]
        gt_z_norm = torch.linalg.vector_norm(gt_z_miss)
        if gt_z_norm == 0:
            raise ValueError('Ground-truth missing-node Z norm is zero')
        z_rel_l2 = torch.linalg.vector_norm(est_center[2, missing] - gt_z_miss) / gt_z_norm

        obs_diff = (self.op(xhat) - y).double()
        obs_rmse_norm = torch.sqrt(torch.mean(obs_diff ** 2))
        obs_rmse_phys = obs_rmse_norm * self.scale
        return {
            'missing_xyz_relative_l2': xyz_rel_l2.float(),
            'missing_z_relative_l2': z_rel_l2.float(),
            'missing_xyz_relative_l2_physical': xyz_rel_l2.float(),
            'missing_z_relative_l2_physical': z_rel_l2.float(),
            'obs_rmse_normalized': obs_rmse_norm.float(),
            'obs_rmse_physical': obs_rmse_phys.float(),
        }
