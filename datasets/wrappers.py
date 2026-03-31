
import random
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from datasets import register
from utils import make_coord


def resize_fn(img, size):
    return transforms.ToTensor()(
        transforms.Resize(size, InterpolationMode.BICUBIC)(
            transforms.ToPILImage()(img)))


def resize_tensor_fn(img, size):
    if isinstance(size, int):
        size = (size, size)
    img = img.unsqueeze(0)
    img = F.interpolate(img, size=size, mode='bilinear', align_corners=False)
    return img.squeeze(0)


@register('sr-implicit-downsampled-fast')
class SRImplicitDownsampledFast(Dataset):

    def __init__(self, dataset, inp_size=None, scale_min=1, scale_max=None,
                 augment=False):
        self.dataset = dataset
        self.inp_size = inp_size
        self.scale_min = scale_min
        if scale_max is None:
            scale_max = scale_min
        self.scale_max = scale_max
        self.augment = augment

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img = self.dataset[idx]
        s = random.uniform(self.scale_min, self.scale_max)

        if self.inp_size is None:
            h_lr = math.floor(img.shape[-2] / s + 1e-9)
            w_lr = math.floor(img.shape[-1] / s + 1e-9)
            h_hr = round(h_lr * s)
            w_hr = round(w_lr * s)
            img = img[:, :h_hr, :w_hr]
            img_down = resize_fn(img, (h_lr, w_lr))
            crop_lr, crop_hr = img_down, img
        else:
            h_lr = self.inp_size
            w_lr = self.inp_size
            h_hr = round(h_lr * s)
            w_hr = round(w_lr * s)
            x0 = random.randint(0, img.shape[-2] - w_hr)
            y0 = random.randint(0, img.shape[-1] - w_hr)
            crop_hr = img[:, x0: x0 + w_hr, y0: y0 + w_hr]
            crop_lr = resize_fn(crop_hr, w_lr)

        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment(x):
                if hflip:
                    x = x.flip(-2)
                if vflip:
                    x = x.flip(-1)
                if dflip:
                    x = x.transpose(-2, -1)
                return x

            crop_lr = augment(crop_lr)
            crop_hr = augment(crop_hr)

        hr_coord = make_coord([h_hr, w_hr], flatten=False)
        hr_rgb = crop_hr

        if self.inp_size is not None:
            idx = torch.tensor(np.random.choice(h_hr * w_hr, h_lr * w_lr, replace=False))
            hr_coord = hr_coord.view(-1, hr_coord.shape[-1])
            hr_coord = hr_coord[idx, :]
            hr_coord = hr_coord.view(h_lr, w_lr, hr_coord.shape[-1])

            hr_rgb = crop_hr.contiguous().view(crop_hr.shape[0], -1)
            hr_rgb = hr_rgb[:, idx]
            hr_rgb = hr_rgb.view(crop_hr.shape[0], h_lr, w_lr)

        cell = torch.tensor([2 / crop_hr.shape[-2], 2 / crop_hr.shape[-1]], dtype=torch.float32)

        return {
            'inp': crop_lr,
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_rgb
        }


@register('sr-implicit-downsampled-lf')
class SRImplicitDownsampledLF(Dataset):

    def __init__(self, dataset, inp_size=None, scale_min=1, scale_max=None,
                 augment=False):
        self.dataset = dataset
        self.inp_size = inp_size
        self.scale_min = scale_min
        if scale_max is None:
            scale_max = scale_min
        self.scale_max = scale_max
        self.augment = augment

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img = self.dataset[idx]
        assert img.dim() == 3 and img.shape[0] % 3 == 0, 'Expect stacked RGB SAIs'

        n_views = img.shape[0] // 3
        center_index = n_views // 2
        center_rgb_offset = center_index * 3

        s = random.uniform(self.scale_min, self.scale_max)

        if self.inp_size is None:
            h_lr = math.floor(img.shape[-2] / s + 1e-9)
            w_lr = math.floor(img.shape[-1] / s + 1e-9)
            h_hr = round(h_lr * s)
            w_hr = round(w_lr * s)
            img = img[:, :h_hr, :w_hr]
            img_down = resize_tensor_fn(img, (h_lr, w_lr))
            crop_lr, crop_hr = img_down, img
        else:
            h_lr = self.inp_size
            w_lr = self.inp_size
            h_hr = round(h_lr * s)
            w_hr = round(w_lr * s)
            x0 = random.randint(0, img.shape[-2] - w_hr)
            y0 = random.randint(0, img.shape[-1] - w_hr)
            crop_hr = img[:, x0: x0 + w_hr, y0: y0 + w_hr]
            crop_lr = resize_tensor_fn(crop_hr, w_lr)

        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment(x):
                if hflip:
                    x = x.flip(-2)
                if vflip:
                    x = x.flip(-1)
                if dflip:
                    x = x.transpose(-2, -1)
                return x

            crop_lr = augment(crop_lr)
            crop_hr = augment(crop_hr)

        hr_coord = make_coord([h_hr, w_hr], flatten=False)
        hr_rgb = crop_hr[center_rgb_offset:center_rgb_offset + 3, :, :]

        if self.inp_size is not None:
            idx_sel = torch.tensor(np.random.choice(h_hr * w_hr, h_lr * w_lr, replace=False))
            hr_coord = hr_coord.view(-1, hr_coord.shape[-1])
            hr_coord = hr_coord[idx_sel, :]
            hr_coord = hr_coord.view(h_lr, w_lr, hr_coord.shape[-1])

            hr_rgb = hr_rgb.contiguous().view(hr_rgb.shape[0], -1)
            hr_rgb = hr_rgb[:, idx_sel]
            hr_rgb = hr_rgb.view(3, h_lr, w_lr)

        cell = torch.tensor([2 / crop_hr.shape[-2], 2 / crop_hr.shape[-1]], dtype=torch.float32)

        grid_u = getattr(self.dataset, 'grid_u', None)
        grid_v = getattr(self.dataset, 'grid_v', None)
        if grid_u is None or grid_v is None:
            grid_u = grid_v = int(math.sqrt(n_views))
        assert grid_u * grid_v == n_views, 'grid size mismatch with number of views'

        u_coords = torch.linspace(-1.0, 1.0, steps=grid_u, dtype=crop_lr.dtype, device=crop_lr.device)
        v_coords = torch.linspace(-1.0, 1.0, steps=grid_v, dtype=crop_lr.dtype, device=crop_lr.device)

        uv_channels = torch.zeros((2 * n_views, crop_lr.shape[-2], crop_lr.shape[-1]),
                                  dtype=crop_lr.dtype, device=crop_lr.device)
        for u_idx in range(grid_u):
            for v_idx in range(grid_v):
                view_idx = u_idx * grid_v + v_idx
                uv_channels[2 * view_idx, :, :] = u_coords[u_idx]       
                uv_channels[2 * view_idx + 1, :, :] = v_coords[v_idx]     
        uv_channels = (uv_channels + 1.0) * 0.5 

        interleaved = []
        for view_idx in range(n_views):
            rgb_slice = crop_lr[view_idx * 3:(view_idx + 1) * 3, :, :]           
            uv_slice = uv_channels[view_idx * 2:(view_idx + 1) * 2, :, :]        
            interleaved.append(rgb_slice) 
            interleaved.append(uv_slice)
        crop_lr = torch.cat(interleaved, dim=0)

        coord_h, coord_w = hr_coord.shape[:2]
        center_u = getattr(self.dataset, 'center_u', grid_u // 2)
        center_v = getattr(self.dataset, 'center_v', grid_v // 2)
        coord_uv = torch.zeros((coord_h, coord_w, 2), dtype=hr_coord.dtype, device=hr_coord.device)
        coord_uv[..., 0] = u_coords[center_u]
        coord_uv[..., 1] = v_coords[center_v]

        return {
            'inp': crop_lr,
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_rgb,
            'coord_uv': coord_uv
        }
