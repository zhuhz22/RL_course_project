"""Flow-GRPO (Liu et al., 2025) in the toy training ground.

ODE-to-SDE conversion gives Gaussian reverse transitions; GRPO uses
group-normalized terminal-reward advantages with a PPO clip on the
per-step transition ratio and a closed-form KL to the reference policy.

We discretize the reverse SDE with the DDIM-style transition
    x_s = A x_t - B v(x_t,t) + rho eps
(see diffusion_rl.flow), for which the transition density is exactly the
isotropic Gaussian N(A x_t - B v, rho^2 I). The mapping to Flow-GRPO's
noise level is a = eta * sqrt(2).
"""
from __future__ import annotations

import math

import torch

from ..flow import make_time_grid, sample_sde
from ..utils import grad_norm_and_clip
from .common import RLCtx, group_advantages, group_std_normalize


def run_iteration(ctx: RLCtx) -> dict:
    cfg = ctx.cfg.algo
    B = int(cfg.batch_groups)
    G = int(cfg.group_size)
    n = B * G
    T = int(cfg.rollout_steps)
    d = ctx.task.dim
    device = ctx.device
    eta = float(cfg.get("sde_eta", 0.5))
    clip_eps = float(cfg.get("clip_eps", 0.2))
    beta_kl = float(cfg.get("kl_beta", 0.01))
    inner = int(cfg.get("inner_epochs", 1))
    adv_floor_std = bool(cfg.get("adv_floor_std", False))

    ts = make_time_grid(T, device)
    x1 = torch.randn(n, d, generator=ctx.generator, device=device)

    with torch.no_grad():
        res = sample_sde(ctx.model, x1, ts, eta, generator=ctx.generator, store_all=True)
    x0 = res["x0"].detach()
    R = ctx.reward(x0).reshape(B, G)
    A_adv, R_mean, R_std = group_advantages(R)
    R_flat = R.reshape(-1)
    A_flat = A_adv.reshape(-1)

    xs = res["xs"]      # list of T+1 tensors
    vs_old = res["vs"]  # list of T tensors
    coeffs = res["coeffs"]
    x_t = torch.stack(xs[:-1], dim=0)        # (T,n,d) states at which actions are taken
    x_s = torch.stack(xs[1:], dim=0)         # (T,n,d) next states
    v_old = torch.stack(vs_old, dim=0)       # (T,n,d)
    A_t = torch.tensor([c[0] for c in coeffs], device=device, dtype=torch.float32)[:, None, None]
    B_t = torch.tensor([c[1] for c in coeffs], device=device, dtype=torch.float32)[:, None, None]
    rho2_t = torch.tensor([c[2] for c in coeffs], device=device, dtype=torch.float32)[:, None, None]
    valid_bool = rho2_t[:, 0, 0] > 0  # final deterministic step has rho=0
    valid = valid_bool.to(torch.float32)
    denom = valid.sum().clamp_min(1.0)
    # avoid 0/0 on the deterministic final step before masking
    rho2_safe = torch.where(valid_bool[:, None], rho2_t[:, 0, 0][:, None], torch.ones_like(rho2_t[:, 0, 0][:, None]))

    t_rep = torch.repeat_interleave(ts[:-1], n)
    adv = A_flat.reshape(1, n).expand(T, n)

    stats = {}
    for ep in range(inner):
        v_new = ctx.model(x_t.reshape(-1, d), t_rep).reshape(T, n, d)
        with torch.no_grad():
            v_ref = ctx.ref_model(x_t.reshape(-1, d), t_rep).reshape(T, n, d)

        mean_new = A_t * x_t - B_t * v_new
        mean_old = A_t * x_t - B_t * v_old
        logp_new = -0.5 * ((x_s - mean_new) ** 2).sum(-1) / rho2_safe
        logp_old = -0.5 * ((x_s - mean_old) ** 2).sum(-1) / rho2_safe
        log_ratio = (logp_new - logp_old).clamp(-20.0, 20.0)
        ratio = log_ratio.exp()

        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        policy_loss = -torch.minimum(unclipped, clipped)

        kl = B_t[:, 0, 0][:, None] ** 2 * ((v_new - v_ref) ** 2).sum(-1) / (2.0 * rho2_safe)
        loss = ((policy_loss + beta_kl * kl) * valid[:, None]).sum() / denom

        ctx.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gn = grad_norm_and_clip(ctx.model.parameters(), float(cfg.get("grad_clip", 1.0)))
        ctx.optimizer.step()
        if ctx.scheduler is not None:
            ctx.scheduler.step()

        with torch.no_grad():
            mask = valid.bool()
            stats = {
                "algo/loss": float(loss),
                "algo/policy_loss": float((policy_loss * valid[:, None]).sum() / denom),
                "algo/kl": float((kl * valid[:, None]).sum() / denom),
                "algo/ratio_mean": float(ratio[mask].mean()),
                "algo/clip_frac": float(((ratio[mask] - 1.0).abs() > clip_eps).float().mean()),
                "algo/grad_norm": gn,
                "algo/log_ratio_abs": float(log_ratio[mask].abs().mean()),
            }

    stats.update(
        {
            "algo/reward_mean": float(R_mean.mean()),
            "algo/reward_std": float(R_std.mean()),
            "algo/reward_batch_std": float(R_flat.std()),
            "algo/advantage_abs_mean": float(A_flat.abs().mean()),
            "algo/reward_raw_mean": float(ctx.reward.raw(x0).mean()),
            "algo/sde_eta": eta,
            "algo/n_traj": float(n),
            "algo/nfe": float(n * T),
        }
    )
    return stats
