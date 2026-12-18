"""Uniform hypersphere shell in high dimension.

x = radius * u + sigma * eps,  u ~ Unif(S^{d-1}),  eps ~ N(0, I).

The angular part is exactly uniform, which makes reward-tilted reference
distributions analytically tractable (e.g., a linear reward induces a von
Mises-Fisher tilt; a quadratic reward induces a symmetric two-cap tilt).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .base import Task


@dataclass
class SphereShell(Task):
    dim: int = 1024
    radius: float = 1.0
    sigma: float = 0.05
    name: str = "sphere"

    def sample(self, n, generator=None, device="cpu", dtype=torch.float32):
        u = torch.randn(n, self.dim, generator=generator, device=device, dtype=dtype)
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        noise = torch.randn(n, self.dim, generator=generator, device=device, dtype=dtype)
        return self.radius * u + self.sigma * noise

    def describe(self) -> dict:
        return {
            "task": self.name,
            "dim": self.dim,
            "radius": self.radius,
            "sigma": self.sigma,
        }

    # ------------------------------------------------------------------
    # Analytic reference quantities
    # ------------------------------------------------------------------
    def projection_std(self) -> float:
        """Std of <x, w> for a fixed unit w (exact for the radial shell)."""
        return (self.radius ** 2 / self.dim + self.sigma ** 2) ** 0.5

    def expected_sq_norm(self) -> float:
        return self.radius ** 2 + self.dim * self.sigma ** 2
