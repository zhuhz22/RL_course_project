"""Shared state and helpers for RL algorithms."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn

from ..rewards import Reward
from ..tasks import Task


@dataclass
class RLCtx:
    model: nn.Module
    optimizer: torch.optim.Optimizer
    cfg: Any
    task: Task
    reward: Reward
    device: torch.device
    generator: torch.Generator
    iteration: int
    global_samples: int = 0
    global_nfe: int = 0
    ref_model: Optional[nn.Module] = None
    old_model: Optional[nn.Module] = None
    scheduler: Any = None
    state: dict = field(default_factory=dict)


def group_advantages(R: torch.Tensor, eps: float = 1e-6):
    """Group-normalized advantages. R: (B, G) -> A, group mean, group std."""
    mean = R.mean(dim=1, keepdim=True)
    std = R.std(dim=1, keepdim=True, unbiased=False)
    A = (R - mean) / (std + eps)
    return A, mean, std


def group_std_normalize(R: torch.Tensor, eps: float = 1e-6):
    """Center and scale rewards within each group."""
    mean = R.mean(dim=1, keepdim=True)
    std = R.std(dim=1, keepdim=True, unbiased=False)
    return (R - mean) / (std + eps), mean, std


def nft_optimality(R: torch.Tensor, norm: str = "group_std", state: Optional[dict] = None, eps: float = 1e-6):
    """Map raw group rewards to optimality probabilities r in [0,1] (DiffusionNFT)."""
    mean = R.mean(dim=1, keepdim=True)
    if norm == "group_std":
        Z = R.std(dim=1, keepdim=True, unbiased=False).clamp_min(eps)
    elif norm == "fixed":
        Z = torch.ones_like(mean)
    elif norm == "global_ema":
        std_now = R.std(unbiased=False)
        if state is not None:
            prev = state.get("reward_std_ema", float(std_now))
            state["reward_std_ema"] = 0.95 * prev + 0.05 * float(std_now)
            Z = torch.full_like(mean, max(float(state["reward_std_ema"]), eps))
        else:
            Z = torch.full_like(mean, max(float(std_now), eps))
    else:
        raise ValueError(norm)
    A = ((R - mean) / Z).clamp(-1.0, 1.0)
    return 0.5 + 0.5 * A, mean


def per_coord_rms(x: torch.Tensor, dim=-1, keepdim=False) -> torch.Tensor:
    return x.pow(2).mean(dim=dim, keepdim=keepdim).sqrt()


def statewise_mean(x: torch.Tensor) -> float:
    return float(x.detach().float().mean())
