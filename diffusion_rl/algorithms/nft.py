"""DiffusionNFT (Zheng et al., 2025) in the toy training ground.

Forward-process RL: roll out clean endpoints with a (possibly lagged)
data-collection policy, turn group-relative rewards into optimality
probabilities r in [0,1], and regress implicit positive/negative
velocity branches onto the forward flow-matching target. The rollout
policy is updated by a soft EMA, which provides the stabilizing
restoration force analyzed in DiffusionART.
"""
from __future__ import annotations

import torch

from ..flow import forward_noise, make_time_grid, sample_ode
from ..utils import grad_norm_and_clip, soft_update
from .common import RLCtx, group_advantages, nft_optimality


def _adaptive_branch_loss(v_branch, x_t, t, x0, target_v, adaptive: bool):
    if adaptive:
        x0_pred = x_t - t[:, None] * v_branch
        diff = x0_pred - x0
        num = (diff ** 2).sum(dim=-1)
        den = diff.abs().mean(dim=-1).detach() + 1e-6
        return num / den / x0.shape[1]  # normalize by D; constant factor
    return (v_branch - target_v).pow(2).mean(dim=-1)


def run_iteration(ctx: RLCtx) -> dict:
    cfg = ctx.cfg.algo
    B = int(cfg.batch_groups)
    G = int(cfg.group_size)
    n = B * G
    T = int(cfg.rollout_steps)
    d = ctx.task.dim
    device = ctx.device
    beta = float(cfg.get("beta", 1.0))
    inner = int(cfg.get("inner_steps", 1))
    adaptive = bool(cfg.get("adaptive_weight", True))
    norm = str(cfg.get("reward_norm", "group_std"))
    eta_slope = float(cfg.get("ema_slope", 0.005))
    eta_max = float(cfg.get("ema_max", 0.5))

    ts = make_time_grid(T, device)
    x1 = torch.randn(n, d, generator=ctx.generator, device=device)
    rollout_model = ctx.old_model if ctx.old_model is not None else ctx.model
    x0 = sample_ode(rollout_model, x1, ts, method=str(cfg.get("rollout_method", "euler")))[0].detach()
    R = ctx.reward(x0).reshape(B, G)
    r, R_mean = nft_optimality(R, norm=norm, state=ctx.state)
    r_flat = r.reshape(-1)
    R_flat = R.reshape(-1)

    ts_int = ts[1:-1] if ts.numel() > 2 else ts
    stats = {}
    for _ in range(inner):
        tidx = torch.randint(0, ts_int.numel(), (n,), generator=ctx.generator, device=device)
        t = ts_int[tidx]
        eps = torch.randn(n, d, generator=ctx.generator, device=device)
        x_t = forward_noise(x0, t, eps)
        target_v = eps - x0

        with torch.no_grad():
            v_old = rollout_model(x_t, t)
        v = ctx.model(x_t, t)
        v_pos = (1.0 - beta) * v_old + beta * v
        v_neg = (1.0 + beta) * v_old - beta * v

        l_pos = _adaptive_branch_loss(v_pos, x_t, t, x0, target_v, adaptive)
        l_neg = _adaptive_branch_loss(v_neg, x_t, t, x0, target_v, adaptive)
        loss = (r_flat * l_pos + (1.0 - r_flat) * l_neg).mean()

        ctx.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gn = grad_norm_and_clip(ctx.model.parameters(), float(cfg.get("grad_clip", 1.0)))
        ctx.optimizer.step()
        if ctx.scheduler is not None:
            ctx.scheduler.step()

        stats = {
            "algo/loss": float(loss),
            "algo/loss_pos": float(l_pos.mean()),
            "algo/loss_neg": float(l_neg.mean()),
            "algo/grad_norm": gn,
            "algo/beta": beta,
        }

    # soft update of the data-collection policy (keep-coefficient eta_i)
    keep = min(eta_max, eta_slope * (ctx.iteration + 1))
    if ctx.old_model is not None:
        soft_update(ctx.old_model, ctx.model, keep=keep)
        with torch.no_grad():
            lag = sum(
                float((o - m).abs().mean())
                for o, m in zip(ctx.old_model.parameters(), ctx.model.parameters())
            ) / max(1, len(list(ctx.model.parameters())))
        stats["algo/old_lag"] = lag
    stats.update(
        {
            "algo/r_mean": float(r_flat.mean()),
            "algo/r_std": float(r_flat.std()),
            "algo/ema_keep": keep,
            "algo/reward_mean": float(R_mean.mean()),
            "algo/reward_batch_std": float(R_flat.std()),
            "algo/reward_raw_mean": float(ctx.reward.raw(x0).mean()),
            "algo/n_traj": float(n),
            "algo/nfe": float(n * T),
        }
    )
    return stats
