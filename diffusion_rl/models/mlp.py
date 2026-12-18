"""Small MLP velocity network with Fourier time embedding and FiLM blocks."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int = 64, max_freq: float = 1000.0):
        super().__init__()
        assert dim % 2 == 0
        freqs = torch.exp(torch.linspace(0.0, math.log(max_freq), dim // 2)) * (2.0 * math.pi)
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (n,)
        args = t[:, None] * self.freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FiLMBlock(nn.Module):
    def __init__(self, hidden: int, inner: int, use_norm: bool = True):
        super().__init__()
        self.use_norm = bool(use_norm)
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False) if use_norm else None
        self.film = nn.Linear(hidden, 2 * hidden)
        self.fc1 = nn.Linear(hidden, inner)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(inner, hidden)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(temb).chunk(2, dim=-1)
        z = self.norm(h) if self.use_norm else h
        z = z * (1.0 + scale) + shift
        return h + self.fc2(self.act(self.fc1(z)))


class VelocityMLP(nn.Module):
    """Predicts v(x,t) ~ eps - x0 for rectified flow (t=0 data, t=1 noise)."""

    def __init__(
        self,
        dim: int = 1024,
        hidden: int = 384,
        depth: int = 3,
        inner: int | None = None,
        time_dim: int = 64,
        use_norm: bool = True,
        final_norm: bool = False,
        norm_feature: bool = False,
        linear_skip: bool = True,
    ):
        super().__init__()
        inner = inner or hidden * 2
        self.dim = dim
        self.norm_feature = bool(norm_feature)
        self.time_embed = TimeEmbedding(time_dim)
        t_in = time_dim + 1 if self.norm_feature else time_dim
        self.t_mlp = nn.Sequential(
            nn.Linear(t_in, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.x_in = nn.Linear(dim, hidden)
        self.blocks = nn.ModuleList([FiLMBlock(hidden, inner, use_norm=use_norm) for _ in range(depth)])
        self.final_norm = bool(final_norm)
        self.out_norm = nn.LayerNorm(hidden, elementwise_affine=False) if final_norm else None
        self.out = nn.Linear(hidden, dim)
        # Time-gated linear skip v += g(t) * x. Crucially this lets the network
        # represent a time-dependent linear scaling of the state (the dominant
        # structure of high-dimensional radial flows) which a LayerNorm-based
        # residual trunk struggles to express.
        self.use_linear_skip = bool(linear_skip)
        if self.use_linear_skip:
            self.skip_net = nn.Sequential(nn.Linear(t_in, 64), nn.SiLU(), nn.Linear(64, 1))
            nn.init.zeros_(self.skip_net[-1].weight)
            nn.init.zeros_(self.skip_net[-1].bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        if not torch.is_tensor(t):
            t = torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype)
        elif t.dim() == 0:
            t = t.expand(x.shape[0])
        temb_in = self.time_embed(t)
        if self.norm_feature:
            # log input magnitude lets the network modulate the output scale
            mag = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            temb_in = torch.cat([temb_in, torch.log(mag)], dim=-1)
        temb = self.t_mlp(temb_in)
        h = self.x_in(x) + temb
        for block in self.blocks:
            h = block(h, temb)
        if self.out_norm is not None:
            h = self.out_norm(h)
        v = self.out(h)
        if self.use_linear_skip:
            v = v + self.skip_net(temb_in) * x
        return v


def build_model(cfg: dict, dim: int) -> VelocityMLP:
    return VelocityMLP(
        dim=dim,
        hidden=int(cfg.get("hidden", 384)),
        depth=int(cfg.get("depth", 3)),
        inner=int(cfg.get("inner", 0)) or None,
        time_dim=int(cfg.get("time_dim", 64)),
        use_norm=bool(cfg.get("use_norm", True)),
        final_norm=bool(cfg.get("final_norm", False)),
        norm_feature=bool(cfg.get("norm_feature", False)),
        linear_skip=bool(cfg.get("linear_skip", True)),
    )
