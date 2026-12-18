"""Rectified-flow schedules and samplers.

Convention (follows Flow-GRPO / DiffusionNFT):
    t = 0  -> data x0,  t = 1 -> noise x1=eps
    x_t = (1-t) x0 + t eps
    velocity v(x,t) = eps - x0 = dx_t/dt
Reverse sampling integrates t from 1 down to 0.

The stochastic sampler uses the DDIM-style discretization of the eta-
parametrized reverse SDE (DiffusionNFT appendix B.1, Eq. 16). It is
singularity-free at both t=1 and t=0, and each step is a Gaussian
transition  x_s = A(s,t) x_t - B(s,t) v(x_t,t) + rho(s,t) eps' .
The continuous-time noise level matches Flow-GRPO's a = eta * sqrt(2).
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, Optional

import torch

VelocityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


# ---------------------------------------------------------------------------
# Time grid / transition coefficients
# ---------------------------------------------------------------------------


def make_time_grid(
    steps: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    custom_ts: Optional[Iterable[float]] = None,
) -> torch.Tensor:
    """Descending time grid from 1 to 0 (inclusive)."""
    if custom_ts is not None:
        ts = torch.tensor(list(custom_ts), device=device, dtype=dtype)
    else:
        ts = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=dtype)
    assert ts[0] == 1.0 and ts[-1] == 0.0, "grid must include t=1 and t=0"
    assert torch.all(ts[:-1] > ts[1:]), "grid must be strictly descending"
    return ts


def ddim_coeffs(t: float, s: float, eta: float) -> tuple[float, float, float]:
    """Coefficients of the eta-SDE reverse step from t to s<t.

    x_s = A x_t - B v(x_t,t) + rho * eps,   eps ~ N(0,I)

    eta=0 gives deterministic Euler ODE; eta=1 gives maximum-variance SDE.
    """
    assert 0.0 < t <= 1.0, t
    assert 0.0 <= s < t, (s, t)
    eta = float(eta)
    if t >= 1.0:
        ratio = 0.0
    else:
        ratio = (s * s * (1.0 - t) ** 2) / (t * t * (1.0 - s) ** 2)
        ratio = min(max(ratio, 0.0), 1.0)
    rho2 = eta * eta * s * s * (1.0 - ratio)
    rho2 = max(rho2, 0.0)
    gamma = math.sqrt(max(s * s - rho2, 0.0))
    A = (1.0 - s) + gamma
    B = (1.0 - s) * t - gamma * (1.0 - t)
    return A, B, rho2


def step_oe(x: torch.Tensor, v: torch.Tensor, t: float, s: float) -> torch.Tensor:
    """Deterministic Euler step."""
    return x - (t - s) * v


def step_sde(
    x: torch.Tensor,
    v: torch.Tensor,
    t: float,
    s: float,
    eta: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    A, B, rho2 = ddim_coeffs(t, s, eta)
    mean = A * x - B * v
    if rho2 > 0.0:
        eps = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        return mean + math.sqrt(rho2) * eps
    return mean


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------


@torch.no_grad()
def sample_ode(
    velocity_fn: VelocityFn,
    x1: torch.Tensor,
    ts: torch.Tensor,
    method: str = "euler",
    snapshot_indices: Optional[Iterable[int]] = None,
) -> tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    """Deterministic PF-ODE sampling. Returns (x0, snapshots_by_step_index)."""
    snapshot_indices = set(snapshot_indices or [])
    x = x1
    snaps: Dict[int, torch.Tensor] = {}
    if 0 in snapshot_indices:
        snaps[0] = x
    n_steps = ts.numel() - 1
    for i in range(n_steps):
        t = float(ts[i].item())
        s = float(ts[i + 1].item())
        v = velocity_fn(x, ts[i])
        if method == "euler":
            x = step_oe(x, v, t, s)
        elif method == "heun":
            x_euler = step_oe(x, v, t, s)
            v2 = velocity_fn(x_euler, ts[i + 1])
            x = x - 0.5 * (t - s) * (v + v2)
        else:
            raise ValueError(f"unknown ODE method {method}")
        if (i + 1) in snapshot_indices:
            snaps[i + 1] = x
    return x, snaps


def sample_ode_traj(velocity_fn: VelocityFn, x1: torch.Tensor, ts: torch.Tensor) -> dict:
    """Deterministic Euler rollout keeping every state and velocity (for ART)."""
    x = x1
    xs = [x]
    vs = []
    n_steps = ts.numel() - 1
    with torch.no_grad():
        for i in range(n_steps):
            t = float(ts[i].item())
            s = float(ts[i + 1].item())
            v = velocity_fn(x, ts[i])
            v_det = v.detach()
            vs.append(v_det)
            x = step_oe(x, v_det, t, s)
            xs.append(x)
    return {"x0": x, "xs": xs, "vs": vs}


def sample_sde(
    velocity_fn: VelocityFn,
    x1: torch.Tensor,
    ts: torch.Tensor,
    eta: float,
    generator: Optional[torch.Generator] = None,
    store_all: bool = False,
    snapshot_indices: Optional[Iterable[int]] = None,
) -> dict:
    """Stochastic reverse-SDE sampling (DDIM-style discretization).

    Returns dict with:
        x0          final samples
        xs          list of states (T+1) if store_all
        vs          list of velocity evaluations (T) if store_all
        coeffs      list of (A,B,rho2) per step if store_all
        snaps       {step_index: x} for requested snapshots
    """
    snapshot_indices = set(snapshot_indices or [])
    x = x1
    xs = [x] if store_all else None
    vs = [] if store_all else None
    coeffs = [] if store_all else None
    snaps: Dict[int, torch.Tensor] = {}
    if 0 in snapshot_indices:
        snaps[0] = x
    n_steps = ts.numel() - 1
    for i in range(n_steps):
        t = float(ts[i].item())
        s = float(ts[i + 1].item())
        v = velocity_fn(x, ts[i])
        A, B, rho2 = ddim_coeffs(t, s, eta)
        x = step_sde(x, v, t, s, eta, generator=generator)
        if store_all:
            xs.append(x)
            vs.append(v)
            coeffs.append((A, B, rho2))
        if (i + 1) in snapshot_indices:
            snaps[i + 1] = x
    return {"x0": x, "xs": xs, "vs": vs, "coeffs": coeffs, "snaps": snaps}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def forward_noise(x0: torch.Tensor, t: torch.Tensor | float, eps: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(t):
        t = torch.full((x0.shape[0],), float(t), device=x0.device, dtype=x0.dtype)
    t = t.reshape(-1, 1)
    return (1.0 - t) * x0 + t * eps


def velocity_to_x0(x_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
    if not torch.is_tensor(t):
        t = torch.full((x_t.shape[0],), float(t), device=x_t.device, dtype=x_t.dtype)
    return x_t - t.reshape(-1, 1) * v


def noise_bank(n: int, d: int, seed: int, device: torch.device | str, dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator(device=torch.device(device).type).manual_seed(int(seed))
    return torch.randn(n, d, generator=g, device=device, dtype=dtype)
