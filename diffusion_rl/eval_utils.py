"""Shared evaluation utilities for pretraining, RL, and diagnostics."""
from __future__ import annotations

from typing import Optional

import torch

from .flow import make_time_grid, sample_ode, sample_sde
from .metrics import (
    distribution_stats,
    mode_coverage_stats,
    reward_summary,
    sliced_wasserstein2,
)


def make_eval_bank(task, n: int, seed: int, device: str | torch.device) -> dict:
    g = torch.Generator(device=torch.device(device).type).manual_seed(int(seed))
    x1 = torch.randn(n, task.dim, generator=g, device=device)
    x_ref = task.sample(n, generator=g, device=device)
    return {"x1": x1, "x_ref": x_ref}


@torch.no_grad()
def eval_model(
    model,
    task,
    bank: dict,
    *,
    steps: int = 10,
    eta: float = 0.5,
    reward_fn=None,
    ode_method: str = "euler",
    compute_sde: bool = True,
    prefix: str = "",
    generator: Optional[torch.Generator] = None,
) -> dict:
    """Evaluate a velocity model: samples, distribution metrics, ODE/SDE gap."""
    model.eval()
    device = bank["x1"].device
    if generator is None:
        # fixed directions across evaluations -> comparable W2 estimates
        generator = torch.Generator(device=device.type).manual_seed(12345)
    ts = make_time_grid(steps, device)
    x_ode, _ = sample_ode(model, bank["x1"], ts, method=ode_method)
    out = {}
    stats = distribution_stats(x_ode)
    for k, v in stats.items():
        out[f"ode_{k}"] = v
    out["ode_w2_target"] = sliced_wasserstein2(x_ode, bank["x_ref"], 64, generator=generator)
    for k, v in mode_coverage_stats(task, x_ode).items():
        out[f"ode_{k}"] = v
    if hasattr(task, "centers") and x_ode.shape[1] >= 2:
        r_xy = x_ode[:, :2].norm(dim=-1)
        out["ode_ring_xy_radius_mean"] = float(r_xy.mean())
        out["ode_ring_xy_radius_std"] = float(r_xy.std())
    if reward_fn is not None:
        r = reward_fn(x_ode)
        out.update({f"ode_{k}": v for k, v in reward_summary(r).items()})
        out["ode_reward_raw_mean"] = float(reward_fn.raw(x_ode).mean())
        if hasattr(reward_fn, "base"):
            out["ode_base_reward_raw_mean"] = float(reward_fn.base.raw(x_ode).mean())
    if compute_sde:
        res = sample_sde(model, bank["x1"], ts, eta, generator=generator)
        x_sde = res["x0"]
        out["sde_w2_target"] = sliced_wasserstein2(x_sde, bank["x_ref"], 64, generator=generator)
        out["ode_sde_w2"] = sliced_wasserstein2(x_ode, x_sde, 64, generator=generator)
        sde_stats = distribution_stats(x_sde)
        for k, v in sde_stats.items():
            out[f"sde_{k}"] = v
        if hasattr(task, "centers") and x_sde.shape[1] >= 2:
            r_xy = x_sde[:, :2].norm(dim=-1)
            out["sde_ring_xy_radius_mean"] = float(r_xy.mean())
            out["sde_ring_xy_radius_std"] = float(r_xy.std())
        if reward_fn is not None:
            out["sde_reward_mean"] = float(reward_fn(x_sde).mean())
    return out
