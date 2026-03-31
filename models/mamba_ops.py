import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import repeat


try:
    import mamba_ssm
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError:
    selective_scan_fn = None


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                       return_last_state=False):
    b, d_in, l = u.shape
    n = A.shape[1]

    if delta_bias is not None:
        delta = delta + delta_bias[..., None]
    if delta_softplus:
        delta = F.softplus(delta)

    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))

    x = torch.zeros((b, d_in, n), device=u.device, dtype=u.dtype)
    ys = []

    raise NotImplementedError("PyTorch fallback is too slow for training. Please install `mamba-ssm`.")


def selective_scan_wrapper(u, delta, A, B, C, D, delta_bias, delta_softplus):
    if selective_scan_fn is not None:
        return selective_scan_fn(u, delta, A, B, C, D, z=None, delta_bias=delta_bias, delta_softplus=delta_softplus,
                                 return_last_state=False)
    else:
        return selective_scan_ref(u, delta, A, B, C, D, None, delta_bias, delta_softplus)



class SS2D(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=3,
            expand=2,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Conv2d(d_model, self.d_inner * 2, kernel_size=1, bias=bias)

        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
        )
        self.act = nn.SiLU()

        self.x_proj = nn.ModuleList([
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False) for _ in range(4)
        ])
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))

        self.dt_projs = nn.ModuleList([
            self.dt_init_fn(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor) for _ in
            range(4)
        ])
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Conv2d(self.d_inner, self.d_model, kernel_size=1, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else nn.Identity()

    @staticmethod
    def dt_init_fn(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)

        dt = torch.exp(
            torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, merge=True):
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=d_inner).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge: A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, merge=True):
        D = torch.ones(d_inner)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge: D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor):
        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hw = x.view(B, C, L)
        x_wh = torch.transpose(x, 2, 3).contiguous().view(B, C, L)
        x_hw_flip = torch.flip(x_hw, dims=[-1])
        x_wh_flip = torch.flip(x_wh, dims=[-1])

        xs = torch.stack([x_hw, x_wh, x_hw_flip, x_wh_flip], dim=1)
        x_dbl = torch.einsum("b k d l, k p d -> b k p l", xs, self.x_proj_weight)

        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight)

        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

        out_y = selective_scan_wrapper(
            xs, dts, As, Bs, Cs, Ds, delta_bias=dt_projs_bias, delta_softplus=True
        ).view(B, K, -1, L)

        y_hw = out_y[:, 0]
        y_wh = out_y[:, 1]
        y_hw_flip = out_y[:, 2]
        y_wh_flip = out_y[:, 3]

        y_wh = torch.transpose(y_wh.view(B, -1, W, H), 2, 3).flatten(2)
        y_hw_flip = torch.flip(y_hw_flip, dims=[-1])
        y_wh_flip = torch.flip(y_wh_flip, dims=[-1])
        y_wh_flip = torch.transpose(y_wh_flip.view(B, -1, W, H), 2, 3).flatten(2)

        return y_hw + y_wh + y_hw_flip + y_wh_flip

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape

        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=1)

        x = self.act(self.conv2d(x))

        y = self.forward_core(x)

        y = y.view(B, -1, H, W)

        y = y.permute(0, 2, 3, 1)
        y = self.out_norm(y)
        y = y.permute(0, 3, 1, 2)

        y = y * F.silu(z)
        out = self.out_proj(y)

        if self.dropout is not None:
            out = self.dropout(out)
        return out



class MambaRefineBlock(nn.Module):
    def __init__(self, dim, depth=1, d_state=8, expand=1):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                SS2D(d_model=dim, d_state=d_state, expand=expand, d_conv=3)
            )

        self.res_scale = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        residual = x
        for layer in self.layers:
            x = x + self.res_scale * layer(x)
        return x