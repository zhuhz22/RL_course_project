"""Base class for toy data distributions."""
from __future__ import annotations

from typing import Optional

import torch


class Task:
    """A data distribution with exact sampling (and optionally analytic velocity)."""

    name: str = "base"
    dim: int = 1024
    has_analytic_velocity: bool = False

    def sample(
        self,
        n: int,
        generator: Optional[torch.Generator] = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        raise NotImplementedError

    def analytic_velocity(self, x: torch.Tensor, t: torch.Tensor | float) -> Optional[torch.Tensor]:
        """Ideal rectified-flow velocity v(x,t)=E[eps-x0|x_t=x] if available.

        Convention: t=0 data, t=1 noise, x_t=(1-t)x0+t*eps, v=eps-x0.
        """
        return None

    def describe(self) -> dict:
        return {"task": self.name, "dim": self.dim}

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.__class__.__name__}({self.describe()})"
