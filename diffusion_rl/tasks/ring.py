"""Mixture of Gaussians on a ring, embedded in high dimension.

Modes live on a circle in the first two coordinates; the remaining
coordinates carry isotropic noise. This gives an analytic posterior
(and thus analytic rectified-flow velocity), plus interpretable
mode-coverage diagnostics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch

from .base import Task


@dataclass
class RingMixture(Task):
    dim: int = 1024
    n_modes: int = 8
    ring_radius: float = 2.0
    blob_std: float = 0.15
    resid_std: float = 0.05
    phase: float = 0.0
    name: str = "ring"
    has_analytic_velocity: bool = True

    centers: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self):
        angles = self.phase + 2.0 * math.pi * torch.arange(self.n_modes, dtype=torch.float32) / self.n_modes
        centers = torch.zeros(self.n_modes, self.dim)
        centers[:, 0] = self.ring_radius * torch.cos(angles)
        centers[:, 1] = self.ring_radius * torch.sin(angles)
        self.centers = centers

    def _centers_on(self, device, dtype) -> torch.Tensor:
        return self.centers.to(device=device, dtype=dtype)

    def _sigma_diag(self, device, dtype) -> torch.Tensor:
        s = torch.full((self.dim,), float(self.resid_std) ** 2, device=device, dtype=dtype)
        s[0] = float(self.blob_std) ** 2
        s[1] = float(self.blob_std) ** 2
        return s

    def sample(self, n, generator=None, device="cpu", dtype=torch.float32):
        centers = self._centers_on(device, dtype)
        idx = torch.randint(0, self.n_modes, (n,), generator=generator, device=device)
        x = torch.zeros(n, self.dim, device=device, dtype=dtype)
        z2 = torch.randn(n, 2, generator=generator, device=device, dtype=dtype) * self.blob_std
        x[:, :2] = centers[idx][:, :2] + z2
        if self.dim > 2:
            rest = torch.randn(n, self.dim - 2, generator=generator, device=device, dtype=dtype)
            x[:, 2:] = rest * self.resid_std
        return x

    def describe(self) -> dict:
        return {
            "task": self.name,
            "dim": self.dim,
            "n_modes": self.n_modes,
            "ring_radius": self.ring_radius,
            "blob_std": self.blob_std,
            "resid_std": self.resid_std,
            "phase": self.phase,
        }

    def expected_sq_norm(self) -> float:
        return (
            self.ring_radius ** 2
            + 2.0 * self.blob_std ** 2
            + max(0, self.dim - 2) * self.resid_std ** 2
        )

    # ------------------------------------------------------------------
    # Analytic rectified-flow velocity
    # ------------------------------------------------------------------
    def analytic_velocity(self, x: torch.Tensor, t: torch.Tensor | float) -> Optional[torch.Tensor]:
        """Exact v(x,t)=E[eps-x0|x_t=x] for the Gaussian mixture posterior.

        v = (x - E[x0 | x_t]) / t, valid for t>0.
        """
        n, d = x.shape
        device, dtype = x.device, x.dtype
        if not torch.is_tensor(t):
            t = torch.full((n,), float(t), device=device, dtype=dtype)
        else:
            t = t.to(device=device, dtype=dtype).reshape(-1)
            if t.numel() == 1:
                t = t.expand(n)
        t = t.clamp_min(1e-4)

        centers = self._centers_on(device, dtype)                    # (M,d)
        sig = self._sigma_diag(device, dtype)                        # (d,)
        tt = t[:, None]                                              # (n,1)
        var = (1.0 - tt) ** 2 * sig[None, :] + tt ** 2               # (n,d)

        # log responsibilities: N(x; (1-t) mu_j, var)
        mt = (1.0 - tt)[:, :, None] * centers[None, :, :]            # (n,M,d)
        diff = x[:, None, :] - mt                                    # (n,M,d)
        logp = -0.5 * (diff ** 2 / var[:, None, :]).sum(dim=-1) - 0.5 * torch.log(var).sum(dim=-1, keepdim=True)
        w = torch.softmax(logp, dim=1)                               # (n,M)

        # posterior mean per coordinate: mu_j + (1-t)*sig/var*(x-(1-t)mu_j)
        a = ((1.0 - tt) * sig[None, :]) / var                        # (n,d)
        post = centers[None, :, :] + a[:, None, :] * diff            # (n,M,d)
        m = (w[:, :, None] * post).sum(dim=1)                        # (n,d)
        return (x - m) / t[:, None]

    # ------------------------------------------------------------------
    # Coverage diagnostics
    # ------------------------------------------------------------------
    @torch.no_grad()
    def mode_assign(self, x: torch.Tensor) -> torch.Tensor:
        centers2 = self._centers_on(x.device, x.dtype)[:, :2]
        d2 = ((x[:, None, :2] - centers2[None, :, :]) ** 2).sum(dim=-1)
        return d2.argmin(dim=-1)

    @torch.no_grad()
    def mode_masses(self, x: torch.Tensor) -> torch.Tensor:
        idx = self.mode_assign(x)
        counts = torch.bincount(idx, minlength=self.n_modes).to(x.dtype)
        return counts / max(1, x.shape[0])

    @torch.no_grad()
    def coverage_stats(self, x: torch.Tensor, hit_threshold: float = 1e-3) -> dict:
        p = self.mode_masses(x)
        ent = -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum()
        ent_norm = ent / math.log(self.n_modes)
        return {
            "mode_entropy_norm": float(ent_norm),
            "mode_max_frac": float(p.max()),
            "mode_min_frac": float(p.min()),
            "modes_hit": int((p > hit_threshold).sum()),
        }
