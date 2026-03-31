import os
import json
from PIL import Image

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from datasets import register

@register('image-folder')
class ImageFolder(Dataset):

    def __init__(self, root_path, split_file=None, split_key=None, first_k=None,
                 repeat=1):
        self.repeat = repeat

        if split_file is None:
            filenames = sorted(os.listdir(root_path))
        else:
            with open(split_file, 'r') as f:
                filenames = json.load(f)[split_key]
        if first_k is not None:
            filenames = filenames[:first_k]

        self.files = []
        for filename in filenames:
            file = os.path.join(root_path, filename)
            self.files.append(transforms.ToTensor()(
                Image.open(file).convert('RGB')))

    def __len__(self):
        return len(self.files) * self.repeat

    def __getitem__(self, idx):
        x = self.files[idx % len(self.files)]
        return x



@register('lf-folder')
class LightFieldFolder(Dataset):

    def __init__(self, root_path, grid_u=5, grid_v=5, repeat=1,
                 center_u=None, center_v=None, full_grid=9):
        self.repeat = repeat
        self.root_path = root_path
        self.grid_u = grid_u
        self.grid_v = grid_v
        self.full_grid = full_grid
        if center_u is None:
            center_u = grid_u // 2
        if center_v is None:
            center_v = grid_v // 2
        self.center_u = center_u
        self.center_v = center_v


        scene_names = sorted([d for d in os.listdir(root_path)
                              if os.path.isdir(os.path.join(root_path, d))])
        self.samples = []
        for scene in scene_names:
            scene_dir = os.path.join(root_path, scene)

            img_files = sorted([f for f in os.listdir(scene_dir)
                                if os.path.isfile(os.path.join(scene_dir, f))])
            

            if grid_u < full_grid or grid_v < full_grid:

                start_u = (full_grid - grid_u) // 2
                start_v = (full_grid - grid_v) // 2
                

                selected_paths = []
                for u in range(start_u, start_u + grid_u):
                    for v in range(start_v, start_v + grid_v):
                        idx = u * full_grid + v
                        if idx < len(img_files):
                            selected_paths.append(os.path.join(scene_dir, img_files[idx]))
                
                if len(selected_paths) == grid_u * grid_v:
                    self.samples.append(selected_paths)
            else:

                    img_paths = [os.path.join(scene_dir, f) for f in img_files[:grid_u * grid_v]]
                    self.samples.append(img_paths)


        self.files = []
        for scene_idx, img_paths in enumerate(self.samples):
            views = [transforms.ToTensor()(Image.open(p).convert('RGB')) for p in img_paths]

            stacked = torch.cat(views, dim=0)
            self.files.append(stacked)


    def __len__(self):
        return len(self.files) * self.repeat

    def __getitem__(self, idx):
        x = self.files[idx % len(self.files)]
        return x

