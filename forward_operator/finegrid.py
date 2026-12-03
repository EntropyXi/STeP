from pathlib import Path
import numpy as np
import torch
from .base import Operator, register_operator


@register_operator('finegrid')
class FineGridMask(Operator):
    def __init__(self, mask_path, height=201, width=151, num_visible=304, sigma=0.0):
        super().__init__(sigma=sigma)
        self.height = height
        self.width = width
        with np.load(Path(mask_path), allow_pickle=False) as data:
            if 'visible_mask' not in data:
                raise KeyError(f"Missing 'visible_mask' in {mask_path}")
            mask = data['visible_mask']
        if mask.dtype != np.bool_ or mask.shape != (height, width) or int(mask.sum()) != num_visible:
            raise ValueError(
                f"Expected bool ({height}, {width}) mask with {num_visible} True entries in {mask_path}, "
                f"got {mask.dtype} {mask.shape} with {int(mask.sum())} True entries"
            )
        self.mask = mask
        self.indices = torch.as_tensor(np.flatnonzero(mask), dtype=torch.long)

    def __call__(self, x):
        if x.shape[-2] < self.height or x.shape[-1] < self.width:
            raise ValueError(f"Expected spatial size >= ({self.height}, {self.width}), got {tuple(x.shape[-2:])}")
        cropped = x[..., :self.height, :self.width]
        return cropped.flatten(-2).index_select(-1, self.indices.to(x.device))
