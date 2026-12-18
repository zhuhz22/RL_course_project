"""DiffusionART (Wan et al., 2026) in the toy training ground.

Aggregation-first reward tilting:
  1. Roll out ODE trajectories with the current policy and cache the
     visited states and predictions v^(0).
  2. Per group, aggregate endpoints and rewards into a covariance
     guidance direction G(c), RMS-normalized (with a data-scale
     adaptation for the toy; see `guidance_norm`).
  3. Two MSE updates on disjoint halves of the rollouts toward the
     frozen target v^(0)(s_t) - G(c) (minus: our velocity convention is
     eps - x0, while DiffusionART's u is x0 - eps).
  4. The second update uses the trust-region mask from the paper, which
     masks excessive outward drift; restoration arises because the
     frozen target is re-fit after the first update.
"""
from __future__ import annotations

import math

import torch

from ..flow import make_time_grid, sample_ode_traj
from ..utils import grad_norm_and_clip
from .common import RLCtx


def _rms(x: torch.Tensor, dim=-1, keepdim=False):
    return x.pow(2).mean(dim=dim, keepdim=keepdim).sqrt()


def _trust_region_mask(
    d_u: torch.Tensor,
    G_b: torch.Tensor,
    t_k: torch.Tensor,
    h_k: torch.Tensor,
    dim: int,
    nu: float,
    delta: float,
) -> torch.Tensor:
    """DiffusionART trust-region mask (1 = keep, 0 = masked).

    d_u: (T, nb, d) displacement in u-space (u = -v); G_b: (T, nb, d) guidance;
    t_k: (T,) state times; h_k: (T,) step size (t_k - t_next).
    """
    diff2 = d_u.pow(2).sum(dim=-1)  # (T, nb)
    nu2 = nu * nu
    t = t_k[:, None]
    h = h_k[:, None]
    m_inner = h * (1.0 + nu2 / 2.0) ** 2 * diff2 / (2.0 * dim * nu2 * t / (1.0 - t).clamp_min(1e-8))
    m_boundary = h * h * diff2 / (2.0 * dim * nu2)
    m = torch.where(t_k[:, None] >= 1.0 - 1e-9, m_boundary, m_inner)
    cond = (d_u * (G_b - d_u)).sum(dim=-1) > 0.0
    masked = (m >= delta) & cond
    return (~masked).to(d_u.dtype)


def run_iteration(ctx: RLCtx) -> dict:
    cfg = ctx.cfg.algo
    B = int(cfg.batch_groups)
    G = int(cfg.group_size)
    n = B * G
    T = int(cfg.rollout_steps)
    d = ctx.task.dim
    device = ctx.device
    nu = float(cfg.get("trust_nu", 0.8))
    delta = float(cfg.get("trust_delta", 1e-5))
    guidance_norm = str(cfg.get("guidance_norm", "data_rms"))
    guidance_scale = float(cfg.get("guidance_scale", 1.0))

    ts = make_time_grid(T, device)
    x1 = torch.randn(n, d, generator=ctx.generator, device=device)
    res = sample_ode_traj(ctx.model, x1, ts)
    x0 = res["x0"]
    xs = res["xs"]  # T+1
    vs = res["vs"]  # T
    R = ctx.reward(x0).reshape(B, G)
    x0g = x0.reshape(B, G, d)

    # ---- aggregation-first guidance G(c) ------------------------------
    Rc = R - R.mean(dim=1, keepdim=True)
    x0c = x0g - x0g.mean(dim=1, keepdim=True)
    cov = (Rc[..., None] * x0c).mean(dim=1)              # (B, d)
    cov_rms = _rms(cov, keepdim=True).clamp_min(1e-8)
    Gvec = cov / cov_rms                                  # unit coordinate RMS
    if guidance_norm == "data_rms":
        scale = _rms(x0g).mean(dim=1, keepdim=True)       # (B,1) coordinate RMS of data
        Gvec = Gvec * scale
    elif guidance_norm == "velocity":
        v_all = torch.stack(vs, dim=0)                    # (T,n,d)
        scale = _rms(v_all).mean().reshape(1, 1)
        Gvec = Gvec * scale
    elif guidance_norm == "unit":
        pass
    else:
        raise ValueError(guidance_norm)
    Gvec = Gvec * guidance_scale
    G_per = Gvec.repeat_interleave(G, dim=0)              # (n, d)

    # ---- states / cached predictions ----------------------------------
    x_states = torch.stack(xs[:-1], dim=0)                # (T, n, d) at t=ts[:-1]
    v_old = torch.stack(vs, dim=0)                        # (T, n, d)
    t_states = ts[:-1]                                    # (T,)
    h_states = (ts[:-1] - ts[1:]).clamp_min(1e-8)         # (T,)
    t_rep_full = t_states.repeat_interleave(n)

    perm = torch.randperm(n, generator=ctx.generator, device=device)
    half = n // 2
    idx1 = perm[:half]
    idx2 = perm[half : 2 * half]

    def _state_loss(indices, mask=None):
        nb = indices.numel()
        x_b = x_states[:, indices]                        # (T, nb, d)
        target = v_old[:, indices] - G_per[indices][None]
        t_b = t_states.repeat_interleave(nb)
        v_pred = ctx.model(x_b.reshape(-1, d), t_b).reshape(T, nb, d)
        per = (v_pred - target).pow(2).mean(dim=-1)       # (T, nb), per-coordinate MSE
        w = t_states[:, None].expand(T, nb)               # DiffusionART weight w = t
        if mask is not None:
            w = w * mask
        return (w * per).sum() / (T * nb)

    # ---- update 1 (disjoint half B1) ----------------------------------
    ctx.optimizer.zero_grad(set_to_none=True)
    loss1 = _state_loss(idx1)
    loss1.backward()
    gn1 = grad_norm_and_clip(ctx.model.parameters(), float(cfg.get("grad_clip", 1.0)))
    ctx.optimizer.step()
    if ctx.scheduler is not None:
        ctx.scheduler.step()

    # ---- update 2 (disjoint half B2) with trust-region mask -----------
    nb2 = idx2.numel()
    x_b2 = x_states[:, idx2]
    v_old2 = v_old[:, idx2]
    G2 = G_per[idx2][None].expand(T, nb2, d)
    with torch.no_grad():
        v_cur = ctx.model(x_b2.reshape(-1, d), t_states.repeat_interleave(nb2)).reshape(T, nb2, d)
    d_u = -(v_cur - v_old2)                               # u = -v
    mask = _trust_region_mask(d_u, G2, t_states, h_states, d, nu, delta)

    ctx.optimizer.zero_grad(set_to_none=True)
    loss2 = _state_loss(idx2, mask=mask)
    loss2.backward()
    gn2 = grad_norm_and_clip(ctx.model.parameters(), float(cfg.get("grad_clip", 1.0)))
    ctx.optimizer.step()
    if ctx.scheduler is not None:
        ctx.scheduler.step()

    with torch.no_grad():
        drift = float((d_u.pow(2).mean(dim=-1)).sqrt().mean())
    return {
        "algo/loss1": float(loss1),
        "algo/loss2": float(loss2),
        "algo/grad_norm1": gn1,
        "algo/grad_norm2": gn2,
        "algo/mask_keep_frac": float(mask.mean()),
        "algo/drift_u_rms": drift,
        "algo/guidance_rms": float(_rms(Gvec).mean()),
        "algo/reward_mean": float(R.mean()),
        "algo/reward_batch_std": float(R.reshape(-1).std()),
        "algo/reward_raw_mean": float(ctx.reward.raw(x0).mean()),
        "algo/trust_nu": nu,
        "algo/n_traj": float(n),
        "algo/nfe": float(n * T),
    }
