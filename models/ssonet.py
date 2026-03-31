import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

import models
from models.galerkin import simple_attn
from models import register
from utils import make_coord

try:
    from .mamba_ops import MambaRefineBlock
except ImportError:
    from models.mamba_ops import MambaRefineBlock


class SELayer(nn.Module):
    def __init__(self, channel, reduction=8):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x)
        y = self.fc(y)
        return x * y.expand_as(x)


class SpatialAngularBlock(nn.Module):
    def __init__(self, channels_per_view, n_views, hidden_channels=24):
        super().__init__()
        self.channels_per_view = channels_per_view
        self.n_views = n_views
        self.hidden_channels = hidden_channels
        self.ang_side = int(math.sqrt(n_views))
        assert self.ang_side * self.ang_side == n_views, 'n_views must be a perfect square'

        self.spa_in = nn.Conv2d(channels_per_view, hidden_channels, 1, bias=False)
        self.spa_conv = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False)
        )
        self.spa_out = nn.Conv2d(hidden_channels, channels_per_view, 1, bias=False)

        self.ang_in = nn.Conv2d(channels_per_view, hidden_channels, 1, bias=False)
        self.ang_conv = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False)
        )
        self.ang_out = nn.Conv2d(hidden_channels, channels_per_view, 1, bias=False)

        c_total = channels_per_view * self.n_views
        self.spa_se = SELayer(c_total, reduction=8)
        self.ang_se = SELayer(c_total, reduction=8)

        self.fuse = nn.Conv2d(c_total * 2, c_total, 1, padding=0, bias=False)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        b, c_total, h, w = x.shape
        assert c_total % self.n_views == 0, 'channel mismatch with n_views'
        c = c_total // self.n_views
        assert c == self.channels_per_view, 'channels_per_view mismatch'

        x_spa = rearrange(x, 'b (n c) h w -> (b n) c h w', n=self.n_views, c=c)
        feat_spa = self.spa_in(x_spa)
        feat_spa = self.spa_conv(feat_spa)
        feat_spa = self.spa_out(feat_spa)
        feat_spa = rearrange(feat_spa, '(b n) c h w -> b (n c) h w', n=self.n_views)
        feat_spa = self.spa_se(feat_spa)

        x_ang = rearrange(x, 'b (u v c) h w -> (b h w) c u v',
                          u=self.ang_side, v=self.ang_side, c=c)
        feat_ang = self.ang_in(x_ang)
        feat_ang = self.ang_conv(feat_ang)
        feat_ang = self.ang_out(feat_ang)
        feat_ang = rearrange(feat_ang, '(b h w) c u v -> b (u v c) h w',
                             b=b, h=h, w=w, u=self.ang_side, v=self.ang_side)

        feat_ang = self.ang_se(feat_ang)
        cat_feat = torch.cat([feat_spa, feat_ang], dim=1)
        out = self.fuse(cat_feat) + x
        return self.lrelu(out)


class EPIAwareBlock(nn.Module):
    def __init__(self, channels_per_view, n_views, hidden_channels=32):
        super().__init__()
        self.channels_per_view = channels_per_view
        self.n_views = n_views
        self.hidden_channels = hidden_channels
        self.ang_side = int(math.sqrt(n_views))
        assert self.ang_side * self.ang_side == n_views, 'n_views must be a perfect square'

        self.hor_in = nn.Conv2d(channels_per_view, hidden_channels, 1, bias=False)
        self.hor_conv = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.hor_out = nn.Conv2d(hidden_channels, channels_per_view, 1, bias=False)

        self.ver_in = nn.Conv2d(channels_per_view, hidden_channels, 1, bias=False)
        self.ver_conv = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.ver_out = nn.Conv2d(hidden_channels, channels_per_view, 1, bias=False)

        c_total = channels_per_view * n_views
        self.hor_se = SELayer(c_total, reduction=8)
        self.ver_se = SELayer(c_total, reduction=8)
        self.fuse = nn.Conv2d(c_total * 2, c_total, 1, bias=False)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        b, c_total, h, w = x.shape
        c = c_total // self.n_views
        u = v = self.ang_side

        x_hor = rearrange(x, 'b (u v c) h w -> (b v w) c u h', u=u, v=v, c=c)
        feat_hor = self.hor_in(x_hor)
        feat_hor = self.hor_conv(feat_hor)
        feat_hor = self.hor_out(feat_hor)
        feat_hor = rearrange(feat_hor, '(b v w) c u h -> b (u v c) h w', b=b, v=v, w=w)
        feat_hor = self.hor_se(feat_hor)

        x_ver = rearrange(x, 'b (u v c) h w -> (b u h) c v w', u=u, v=v, c=c)
        feat_ver = self.ver_in(x_ver)
        feat_ver = self.ver_conv(feat_ver)
        feat_ver = self.ver_out(feat_ver)
        feat_ver = rearrange(feat_ver, '(b u h) c v w -> b (u v c) h w', b=b, u=u, h=h)
        feat_ver = self.ver_se(feat_ver)

        cat_feat = torch.cat([feat_hor, feat_ver], dim=1)
        out = self.fuse(cat_feat) + x
        return self.lrelu(out)


@register('ssonet')
class SSNO(nn.Module):
    def __init__(self, encoder_spec, width=256, blocks=8,
                 sa_blocks=0, epi_blocks=0, n_views=81,
                 sa_hidden_channels=32, epi_hidden_channels=32):
        super().__init__()
        self.width = width
        self.encoder = models.make(encoder_spec)
        self.n_views = n_views
        total_in_channels = encoder_spec['args'].get('n_colors')

        if total_in_channels is None:
            total_in_channels = self.n_views * 5
        if total_in_channels % self.n_views != 0:
            raise ValueError(f'Channel division error: {total_in_channels} / {self.n_views}')

        encoder_spec['args']['n_colors'] = total_in_channels
        self.channels_per_view = total_in_channels // self.n_views
        encoder_out_channels = encoder_spec['args'].get('n_feats', 64)

        pre_blocks = []
        for _ in range(sa_blocks):
            pre_blocks.append(SpatialAngularBlock(
                self.channels_per_view, self.n_views, sa_hidden_channels))
        for _ in range(epi_blocks):
            pre_blocks.append(EPIAwareBlock(
                self.channels_per_view, self.n_views, epi_hidden_channels))
        self.pre_blocks = nn.Sequential(*pre_blocks) if pre_blocks else None

        if self.pre_blocks is not None:
            self.shallow_proj = nn.Conv2d(total_in_channels, encoder_out_channels, 1, bias=False)
            self.post_bridge = nn.Sequential(
                nn.Conv2d(encoder_out_channels * 2, encoder_out_channels, 3, padding=1, bias=False),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(encoder_out_channels, encoder_out_channels, 3, padding=1, bias=False)
            )
        else:
            self.shallow_proj = None
            self.post_bridge = None

        encoder_n_feats = encoder_out_channels
        self.rel_coord_dim = 2
        self.cell_dim = 2
        self.uv_dim = 2
        neighbor_count = 4

        conv00_in_channels = neighbor_count * (encoder_n_feats + self.rel_coord_dim) + self.cell_dim + self.uv_dim
        self.conv00 = nn.Conv2d(conv00_in_channels, self.width, 1)
        self.conv0 = MambaRefineBlock(dim=self.width, depth=max(1, blocks // 2))
        self.conv1 = MambaRefineBlock(dim=self.width, depth=max(1, blocks // 2))
        self.fc1 = nn.Conv2d(self.width, 256, 1)
        self.fc2 = nn.Conv2d(256, 3, 1)

    def gen_feat(self, inp):
        if self.pre_blocks is not None:
            shallow_feat = self.pre_blocks(inp)
            encoder_input = shallow_feat
        else:
            shallow_feat = None
            encoder_input = inp

        deep_feat = self.encoder(encoder_input)

        if shallow_feat is not None:
            bridge = self.shallow_proj(shallow_feat)
            refined_feat = self.post_bridge(torch.cat([deep_feat, bridge], dim=1)) + deep_feat
        else:
            refined_feat = deep_feat

        self.inp = inp
        self.feat = refined_feat
        return self.feat

    def query_rgb(self, coord, cell, coord_uv=None):
        feat = self.feat
        pos_lr = make_coord(feat.shape[-2:], flatten=False).cuda() \
            .permute(2, 0, 1) \
            .unsqueeze(0).expand(feat.shape[0], 2, *feat.shape[-2:])

        rx = 2 / feat.shape[-2] / 2
        ry = 2 / feat.shape[-1] / 2
        vx_lst = [-1, 1]
        vy_lst = [-1, 1]
        eps_shift = 1e-6

        rel_coords = []
        feat_s = []
        areas = []
        for vx in vx_lst:
            for vy in vy_lst:
                coord_ = coord.clone()
                coord_[:, :, :, 0] += vx * rx + eps_shift
                coord_[:, :, :, 1] += vy * ry + eps_shift
                coord_.clamp_(-1 + 1e-6, 1 - 1e-6)

                feat_ = F.grid_sample(feat, coord_.flip(-1), mode='nearest', align_corners=False)
                old_coord = F.grid_sample(pos_lr, coord_.flip(-1), mode='nearest', align_corners=False)
                rel_coord = coord.permute(0, 3, 1, 2) - old_coord
                rel_coord[:, 0, :, :] *= feat.shape[-2]
                rel_coord[:, 1, :, :] *= feat.shape[-1]

                area = torch.abs(rel_coord[:, 0, :, :] * rel_coord[:, 1, :, :])
                areas.append(area + 1e-9)
                rel_coords.append(rel_coord)
                feat_s.append(feat_)

        rel_cell = cell.clone()
        rel_cell[:, 0] *= feat.shape[-2]
        rel_cell[:, 1] *= feat.shape[-1]

        tot_area = torch.stack(areas).sum(dim=0)
        t = areas[0];
        areas[0] = areas[3];
        areas[3] = t
        t = areas[1];
        areas[1] = areas[2];
        areas[2] = t

        for index, area in enumerate(areas):
            feat_s[index] = feat_s[index] * (area / tot_area).unsqueeze(1)

        if coord_uv is not None:
            if coord_uv.dim() == 3:
                coord_uv_tensor = coord_uv.permute(2, 0, 1).unsqueeze(0).contiguous()
            elif coord_uv.dim() == 4:
                coord_uv_tensor = coord_uv.permute(0, 3, 1, 2).contiguous()
            else:
                raise ValueError('coord_uv dimension error')

            coord_uv_tensor = coord_uv_tensor.to(feat.device, dtype=feat.dtype)
            if coord_uv_tensor.shape[0] != feat.shape[0]:
                coord_uv_tensor = coord_uv_tensor.expand(feat.shape[0], -1, -1, -1)
        else:
            coord_uv_tensor = torch.zeros(
                feat.shape[0], self.uv_dim, coord.shape[1], coord.shape[2],
                device=feat.device, dtype=feat.dtype
            )

        grid = torch.cat(
            [
                *rel_coords,
                *feat_s,
                rel_cell.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, coord.shape[1], coord.shape[2]),
                coord_uv_tensor
            ],
            dim=1
        )

        x = self.conv00(grid)
        x = self.conv0(x)
        x = self.conv1(x)

        feat_out = x
        ret = self.fc2(F.gelu(self.fc1(feat_out)))

        total_channels = self.inp.shape[1]
        channels_per_view = 3 + self.uv_dim
        n_views = total_channels // channels_per_view
        center_index = n_views // 2
        center_offset = center_index * channels_per_view
        center_inp = self.inp[:, center_offset:center_offset + 3, :, :]

        ret = ret + F.grid_sample(center_inp, coord.flip(-1), mode='bilinear',
                                  padding_mode='border', align_corners=False)
        return ret

    def forward(self, inp, coord, cell, coord_uv=None):
        self.gen_feat(inp)
        return self.query_rgb(coord, cell, coord_uv)