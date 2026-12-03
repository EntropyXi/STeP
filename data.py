from abc import ABC, abstractmethod
from PIL import Image
import torchvision.transforms as transforms
import torch
from pathlib import Path
from torch.utils.data import Dataset
import numpy as np
from torchvision.transforms import functional as TF
import warnings
import os
import glob

__DATASET__ = {}


def register_dataset(name: str):
    def wrapper(cls):
        if __DATASET__.get(name, None):
            if __DATASET__[name] != cls:
                warnings.warn(f"Name {name} is already registered!", UserWarning)
        __DATASET__[name] = cls
        cls.name = name
        return cls

    return wrapper


def get_dataset(name: str, **kwargs):
    if __DATASET__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __DATASET__[name](**kwargs)


class DiffusionData(ABC, Dataset):
    @abstractmethod
    def get_shape(self):
        pass

    @abstractmethod
    def __getitem__(self, item):
        pass

    @abstractmethod
    def __len__(self):
        pass

    def get_data(self, size=16, sigma=0):
        data = torch.stack([self.__getitem__(i) for i in range(size)], dim=0)
        return data + torch.randn_like(data) * sigma

    def get_random(self, size=16, sigma=2e-3):
        shape = (size, *self.get_shape())
        return torch.randn(shape) * sigma

    def summary(self):
        print('+------------------------------------+')
        print('Dataset Summary')
        print(f"Dataset : {self.name}")
        print(f"Shape   : {self.get_shape()}")
        print(f"Length  : {len(self)}")
        print('+------------------------------------+')



@register_dataset('mri_image')
class MRIImage(DiffusionData):
    def __init__(self, root='dataset/mri', resolution=192, random_flip=True, clip=1, scaling=1e6, length=50000, image_type='amplitude'):
        self.root = Path(root)
        # find all .npy files in root
        pathlist = list(self.root.rglob('*.npy'))
        self.pathlist = sorted(pathlist)
        self.resolution = resolution
        self.length = min(len(pathlist), length)
        self.random_flip = random_flip
        self.clip = clip
        self.scaling = scaling
        self.image_type = image_type # 'real+imag', 'amplitude+phase', 'amplitude'
       
    def __getitem__(self, idx):
        image = torch.from_numpy(np.load(str(self.pathlist[idx])))
        # image = self.get_zoom_in_out(image)
        # normalize image to around [-1, 1]
        if self.scaling is not None:
            image *= self.scaling
        if self.clip is not None:
            image = image.clip(-self.clip, self.clip)
    
        if self.random_flip and np.random.rand() < 0.5:
            image = torch.flip(image, [2])  # left-right flip
        if self.random_flip and np.random.rand() < 0.5:
            image = torch.flip(image, [1])  # top-down flip
        
        if self.image_type == 'real+imag':
            out = image
        elif self.image_type == 'amplitude+phase':
            real = image[0]
            imag = image[1]
            amplitude = torch.sqrt(real**2 + imag**2) * np.sqrt(2) - 1
            phase = torch.atan2(imag, real) / np.pi
            out = torch.stack([amplitude, phase], dim=0)
        elif self.image_type == 'amplitude':
            real = image[0]
            imag = image[1]
            amplitude = torch.sqrt(real**2 + imag**2) * np.sqrt(2) - 1
            out = amplitude.unsqueeze(0)
        return out.float()

    def get_shape(self):
        return 2, self.resolution, self.resolution

    def __len__(self):
        return self.length
  

@register_dataset('mri_video')
class MRIVideo(DiffusionData):
    def __init__(self, root='dataset/mri', resolution=192, frames=12, random_flip=True, clip=1, scaling=1e6, length=50000, image_type='amplitude'):
        self.root = Path(root)
        pathlist = []
        for folder in self.root.glob('*'):
            pathlist += list(folder.glob('*'))
        self.pathlist = sorted(pathlist)
        self.resolution = resolution
        self.frames = frames
        self.length = min(len(pathlist), length)
        self.random_flip = random_flip
        self.clip = clip
        self.scaling = scaling
        self.image_type = image_type # 'real+imag', 'amplitude+phase', 'amplitude'

    def __getitem__(self, idx):
        npy_list = [self.pathlist[idx]/'timeidx={}.npy'.format(i) for i in range(self.frames)]
        video = torch.stack([torch.from_numpy(np.load(str(path))) for path in npy_list]) # [12, 2, H, W]
        # image = self.get_zoom_in_out(image)
        # normalize image to around [-1, 1]
        if self.scaling is not None:
            video *= self.scaling
        if self.clip is not None:
            video = video.clip(-self.clip, self.clip)
    
        if self.random_flip and np.random.rand() < 0.5:
            video = torch.flip(video, [3])  # left-right flip
        if self.random_flip and np.random.rand() < 0.5:
            video = torch.flip(video, [2])  # top-down flip
        
        if self.image_type == 'real+imag':
            out = video
        elif self.image_type == 'amplitude+phase':
            real = video[0]
            imag = video[1]
            amplitude = torch.sqrt(real**2 + imag**2) * np.sqrt(2) - 1
            phase = torch.atan2(imag, real) / np.pi
            out = torch.stack([amplitude, phase], dim=0)
        elif self.image_type == 'amplitude':
            real = video[0]
            imag = video[1]
            amplitude = torch.sqrt(real**2 + imag**2) * np.sqrt(2) - 1
            out = amplitude.unsqueeze(0)
        return out.float()

    def get_shape(self):
        return 2, self.resolution, self.resolution

    def __len__(self):
        return self.length
  

@register_dataset('blackhole_image')
class BlackHoleImage(DiffusionData):
    def __init__(self, root='data/blackhole_image', resolution=256, original_resolution=400,
                 random_flip=True, zoom_in_out=True, zoom_range=[0.75, 1.25], length=50000):  # [0.833, 1.145]
        super().__init__()
        self.root = root
        pathlist = list(Path(root).glob('*.npy'))
        self.pathlist = sorted(pathlist)
        self.resolution = resolution
        self.original_resolution = original_resolution
        self.length = min(len(pathlist), length)
        self.random_flip = random_flip
        self.zoom_in_out = zoom_in_out
        self.zoom_range = zoom_range

    def __len__(self):
        return self.length

    def get_zoom_in_out(self, img):
        if self.zoom_in_out:
            scale = np.random.uniform(self.zoom_range[0], self.zoom_range[1])
            zoom_shape = [
                int(self.resolution * scale),
                int(self.resolution * scale)
            ]
            img = TF.resize(img, zoom_shape, antialias=True)
            if zoom_shape[0] > self.resolution:
                img = TF.center_crop(img, self.resolution)
            elif zoom_shape[0] < self.resolution:
                diff = self.resolution - zoom_shape[0]
                img = TF.pad(
                    img,
                    (diff // 2 + diff % 2, diff // 2 + diff % 2, diff // 2, diff // 2)
                )
        else:
            img = TF.resize(img, (self.resolution, self.resolution), antialias=True)
        return img

    def __getitem__(self, idx):
        image = torch.from_numpy(np.load(str(self.pathlist[idx])))
        image = self.get_zoom_in_out(image)
        # normalize image
        image /= image.max()
        image = 2 * image - 1
        
        if self.random_flip and np.random.rand() < 0.5:
            image = torch.flip(image, [2])  # left-right flip
        if self.random_flip and np.random.rand() < 0.5:
            image = torch.flip(image, [1])  # top-down flip
        return image.float()

    def get_shape(self):
        return 1, self.resolution, self.resolution


@register_dataset('blackhole_video')
class BlackHoleVideo(DiffusionData):
    def __init__(self, root='data/blackhole_video', resolution=256, original_resolution=400,
                 frames=64, random_flip=True, zoom_in_out=True, zoom_range=[0.75, 1.25], permute=False, total_frames=1000, length=1000):  # [0.833, 1.145]
        super().__init__()
        self.root = root
        pathlist = list(Path(root).glob('*'))
        self.pathlist = sorted(pathlist)
        self.resolution = resolution
        self.original_resolution = original_resolution
        self.length = min(len(pathlist), length)
        self.random_flip = random_flip
        self.zoom_in_out = zoom_in_out
        self.zoom_range = zoom_range
        self.frames = frames
        self.permute = permute
        self.total_frames = total_frames

    def __len__(self):
        return self.length

    def get_zoom_in_out(self, img):
        if self.zoom_in_out:
            scale = np.random.uniform(self.zoom_range[0], self.zoom_range[1])
            zoom_shape = [
                int(self.resolution * scale),
                int(self.resolution * scale)
            ]
            img = TF.resize(img, zoom_shape, antialias=True)
            if zoom_shape[0] > self.resolution:
                img = TF.center_crop(img, self.resolution)
            elif zoom_shape[0] < self.resolution:
                diff = self.resolution - zoom_shape[0]
                img = TF.pad(
                    img,
                    (diff // 2 + diff % 2, diff // 2 + diff % 2, diff // 2, diff // 2)
                )
        else:
            img = TF.resize(img, (self.resolution, self.resolution), antialias=True)
        return img

    @staticmethod
    def get_random_frame_list(frames, total_frames):
        if total_frames == frames:
            start = 0
        else:
            start = np.random.randint(0, total_frames - frames)
        return list(range(start, start + frames))

    def __getitem__(self, idx):
        frame_list = self.get_random_frame_list(self.frames, self.total_frames)
        pathlist = [self.pathlist[idx] / '{:05d}.npy'.format(i) for i in frame_list]
        video = torch.stack([torch.from_numpy(np.load(str(path))) for path in pathlist])

        video = self.get_zoom_in_out(video)
        # normalize image
        video /= video.max()
        video = 2 * video - 1
        
        if self.random_flip and np.random.rand() < 0.5:
            video = torch.flip(video, [3])  # left-right flip
        if self.random_flip and np.random.rand() < 0.5:
            video = torch.flip(video, [2])  # top-down flip
        if self.permute:
            video = video.permute(1, 0, 2, 3) # [C, T, H, W]
        return video.float()

    def get_shape(self):
        return self.frames, 1, self.resolution, self.resolution
def _load_finegrid_metadata(root_dir, split):
    import json
    cache = Path(root_dir)
    manifest = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
    if (manifest.get('kind') != 'finegrid_xyz_frames' or manifest.get('format_version') != 1
            or manifest.get('channels') != ['X', 'Y', 'Z']
            or manifest.get('original_shape') != [201, 151]
            or manifest.get('padded_shape') != [224, 160]):
        raise ValueError(f'Unexpected finegrid manifest at {cache}')
    source_ids = json.loads((cache / 'source_ids.json').read_text(encoding='utf-8'))
    frame_ids = json.loads((cache / 'frame_ids.json').read_text(encoding='utf-8'))
    splits = json.loads((cache / 'splits.json').read_text(encoding='utf-8'))
    if split not in splits:
        raise ValueError(f'Unknown finegrid split {split!r}; expected one of {list(splits)}')
    normalizer = json.loads((cache / 'normalizer.json').read_text(encoding='utf-8'))
    scale = float(normalizer['scale'])
    if normalizer.get('method') != 'training_xyz_rms' or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'Invalid finegrid normalizer at {cache}')
    split_set = set(splits[split])
    event_ids = [i for i, sid in enumerate(source_ids) if sid in split_set]
    event_names = [source_ids[i] for i in event_ids]
    if len(event_ids) != len(splits[split]):
        raise ValueError(f'Finegrid split {split!r} does not match source_ids')
    fields_path = cache / 'fields.npy'
    fields = np.load(fields_path, mmap_mode='r', allow_pickle=False)
    expected_shape = (len(source_ids), len(frame_ids), 201, 151, 3)
    if fields.shape != expected_shape or fields.dtype != np.float32 or not fields.flags.c_contiguous:
        raise ValueError(f'Expected C-order float32 {expected_shape} at {fields_path}, got {fields.shape} {fields.dtype}')
    return fields_path, source_ids, frame_ids, event_ids, event_names, scale, expected_shape


class _FineGridBase(DiffusionData):
    PADDING = (0, 9, 0, 23)

    def __init__(self, root='/data2/user/zzx/datasets/finegrid_xyz_frames100_v1', split='train'):
        super().__init__()
        self.root = str(root)
        self.split = split
        (
            self.fields_path,
            self.source_ids,
            self.frame_ids,
            self.event_ids,
            self.event_names,
            self.scale,
            self.expected_shape,
        ) = _load_finegrid_metadata(self.root, split)
        self.n_frames = len(self.frame_ids)
        self._fields = None
        self._fields_pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_fields'] = None
        state['_fields_pid'] = None
        return state

    def _get_fields(self):
        pid = os.getpid()
        if self._fields is None or self._fields_pid != pid:
            self._fields = np.load(self.fields_path, mmap_mode='r', allow_pickle=False)
            self._fields_pid = pid
        return self._fields

    def _pad_and_check(self, arr, context):
        if not np.isfinite(arr).all():
            raise FloatingPointError(f'Non-finite finegrid values at {context}')
        tensor = torch.from_numpy(arr)
        return torch.nn.functional.pad(tensor, self.PADDING)


@register_dataset('finegrid_image')
class FineGridImage(_FineGridBase):
    def __init__(self, root='/data2/user/zzx/datasets/finegrid_xyz_frames100_v1', split='train', length=None):
        super().__init__(root=root, split=split)
        total = len(self.event_ids) * self.n_frames
        self.length = total if length is None else min(total, length)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(f'FineGridImage index out of range: {idx}')
        event_pos, frame_idx = divmod(idx, self.n_frames)
        source_idx = self.event_ids[event_pos]
        frame = self._get_fields()[source_idx, frame_idx]
        arr = np.array(frame.transpose(2, 0, 1), dtype=np.float32, order='C', copy=True)
        arr /= self.scale
        return self._pad_and_check(arr, f'split={self.split}, event={self.source_ids[source_idx]}, frame={self.frame_ids[frame_idx]}')

    def get_shape(self):
        return 3, 224, 160


@register_dataset('finegrid_video')
class FineGridVideo(_FineGridBase):
    def __init__(self, root='/data2/user/zzx/datasets/finegrid_xyz_frames100_v1', split='train', frames=5, length=None):
        super().__init__(root=root, split=split)
        if frames < 1 or frames % 2 == 0 or frames > self.n_frames:
            raise ValueError(f'Expected odd frames in [1, {self.n_frames}], got {frames}')
        self.frames = frames
        self.radius = frames // 2
        self.windows_per_event = self.n_frames - 2 * self.radius
        total = len(self.event_ids) * self.windows_per_event
        self.length = total if length is None else min(total, length)

    def __len__(self):
        return self.length

    def window_index_for(self, source_id, center_frame_id):
        event_pos = self.event_names.index(source_id)
        frame_idx = self.frame_ids.index(center_frame_id)
        if not self.radius <= frame_idx < self.n_frames - self.radius:
            raise IndexError(f'Window centered at frame_id={center_frame_id} crosses event {source_id}')
        return event_pos * self.windows_per_event + (frame_idx - self.radius)

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(f'FineGridVideo index out of range: {idx}')
        event_pos, win_pos = divmod(idx, self.windows_per_event)
        center_idx = self.radius + win_pos
        source_idx = self.event_ids[event_pos]
        window = self._get_fields()[source_idx, center_idx - self.radius:center_idx + self.radius + 1]
        arr = np.array(window.transpose(0, 3, 1, 2), dtype=np.float32, order='C', copy=True)
        arr /= self.scale
        return self._pad_and_check(arr, f'split={self.split}, event={self.source_ids[source_idx]}, center={self.frame_ids[center_idx]}')

    def get_shape(self):
        return self.frames, 3, 224, 160
