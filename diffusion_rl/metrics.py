"""Distribution-level metrics used across training and diagnostics."""
from __future__ import annotations

import math
from typing import Optional

import torch


def _unit_directions(d: int, m: int, generator=None, device="cpu", dtype=torch.float32) -> torch.Tensor:
    dirs = torch.randn(d, m, generator=generator, device=device, dtype=dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-12)
    return dirs


@torch.no_grad()
def sliced_wasserstein2(
    x: torch.Tensor,
    y: torch.Tensor,
    n_dirs: int = 64,
    generator: Optional[torch.Generator] = None,
) -> float:
    """Sliced Wasserstein-2 distance between two equal-size sample sets.

    Projects onto random unit directions, sorted 1-D Wasserstein-2 per
    direction, averaged, then sqrt. This is a squared distance in the
    projection coordinates, averaged over directions.
    """
    assert x.shape == y.shape, (x.shape, y.shape)
    n, d = x.shape
    dirs = _unit_directions(d, n_dirs, generator=generator, device=x.device, dtype=x.dtype)
    px = x @ dirs
    py = y @ dirs
    px, _ = torch.sort(px, dim=0)
    py, _ = torch.sort(py, dim=0)
    return float(torch.sqrt(((px - py) ** 2).mean().clamp_min(0.0)))


@torch.no_grad()
def sliced_wasserstein2_unequal(
    x: torch.Tensor,
    y: torch.Tensor,
    n_dirs: int = 64,
    generator: Optional[torch.Generator] = None,
) -> float:
    """Sliced W2 for unequal sample sizes via quantile interpolation."""
    n, d = x.shape
    m = y.shape[0]
    dirs = _unit_directions(d, n_dirs, generator=generator, device=x.device, dtype=x.dtype)
    px, _ = torch.sort(x @ dirs, dim=0)
    py, _ = torch.sort(y @ dirs, dim=0)
    q = torch.linspace(0.0, 1.0, steps=min(n, m), device=x.device, dtype=x.dtype)
    qx = _quantile_from_sorted(px, q)
    qy = _quantile_from_sorted(py, q)
    return float(torch.sqrt(((qx - qy) ** 2).mean().clamp_min(0.0)))


def _quantile_from_sorted(sorted_cols: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    # sorted_cols: (n, m), q in [0,1]; linear interpolation
    n = sorted_cols.shape[0]
    pos = q * (n - 1)
    lo = torch.floor(pos).long().clamp(0, n - 1)
    hi = torch.ceil(pos).long().clamp(0, n - 1)
    frac = (pos - lo.to(pos.dtype))[:, None]
    return sorted_cols[lo] * (1 - frac) + sorted_cols[hi] * frac


@torch.no_grad()
def distribution_stats(x: torch.Tensor, top_k: int = 8) -> dict:
    """Mean/radial/covariance summary of a sample set (n,d)."""
    n, d = x.shape
    norms = x.norm(dim=1)
    mean_vec = x.mean(dim=0)
    centered = x - mean_vec
    sv = torch.linalg.svdvals(centered) / math.sqrt(n)  # (r,)
    eig = sv ** 2
    total = eig.sum().clamp_min(1e-12)
    pr = float(total ** 2 / (eig ** 2).sum().clamp_min(1e-12))
    top = eig[: min(top_k, eig.numel())] / total
    half = n // 2
    a = x[:half]
    b = x[half : 2 * half]
    cos = (a * b).sum(dim=1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)
    return {
        "mean_norm": float(mean_vec.norm()),
        "radius_mean": float(norms.mean()),
        "radius_std": float(norms.std()),
        "participation_ratio": pr,
        "pr_over_dim": pr / d,
        "top1_var_frac": float(top[0]) if top.numel() else 0.0,
        "top8_var_frac": float(top.sum()),
        "pair_cos_mean": float(cos.mean()),
        "per_coord_var_mean": float(centered.var(dim=0, unbiased=False).mean()),
    }


@torch.no_grad()
def paired_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean per-coordinate RMS distance between two paired sample sets."""
    assert a.shape == b.shape
    return float(((a - b) ** 2).sum(dim=1).mean().sqrt() / math.sqrt(a.shape[1]))


@torch.no_grad()
def reward_summary(r: torch.Tensor) -> dict:
    return {
        "reward_mean": float(r.mean()),
        "reward_std": float(r.std()),
        "reward_min": float(r.min()),
        "reward_max": float(r.max()),
        "reward_q10": float(torch.quantile(r, 0.1)),
        "reward_q50": float(torch.quantile(r, 0.5)),
        "reward_q90": float(torch.quantile(r, 0.9)),
    }


@torch.no_grad()
def mode_coverage_stats(task, x: torch.Tensor) -> dict:
    if not hasattr(task, "coverage_stats"):
        return {}
    return dict(task.coverage_stats(x))
