"""Baselines: continue-pretrain, RFT (best-of-K SFT), RWR, ReFL.

These isolate different aspects of the comparison:
  * continue_pretrain : same supervised flow objective, no reward -> what
                        ordinary training does from the underfit start.
  * rft               : reward used only for selection (rejection SFT).
  * rwr               : reward used as a soft weight on supervised samples.
  * refl              : direct backprop through the differentiable reward
                        (uses reward *gradients*, not just scalar values).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..flow import forward_noise, make_time_grid, sample_ode
from ..utils import grad_norm_and_clip
from .common import RLCtx


def _flow_matching_loss(model, x0, generator, adaptive: bool = False):
    n, d = x0.shape
    device = x0.device
    t = torch.rand(n, generator=generator, device=device)
    eps = torch.randn(n, d, generator=generator, device=device)
    x_t = forward_noise(x0, t, eps)
    target = eps - x0
    pred = model(x_t, t)
    if adaptive:
        diff = pred - target
        num = diff.pow(2).sum(dim=-1)
        den = diff.abs().mean(dim=-1).detach() + 1e-6
        return num / den / d
    return (pred - target).pow(2).mean(dim=-1)


def run_iteration(ctx: RLCtx, name: str) -> dict:
    cfg = ctx.cfg.algo
    B = int(cfg.batch_groups)
    G = int(cfg.group_size)
    n = B * G
    T = int(cfg.rollout_steps)
    d = ctx.task.dim
    device = ctx.device
    ts = make_time_grid(T, device)
    inner = int(cfg.get("inner_steps", 1))

    if name == "continue_pretrain":
        stats = {}
        for _ in range(inner):
            x0 = ctx.task.sample(n, generator=ctx.generator, device=device)
            per = _flow_matching_loss(ctx.model, x0, ctx.generator, adaptive=bool(cfg.get("adaptive_weight", False)))
            loss = per.mean()
            ctx.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = grad_norm_and_clip(ctx.model.parameters(), float(cfg.get("grad_clip", 1.0)))
            ctx.optimizer.step()
            stats = {"algo/loss": float(loss), "algo/grad_norm": gn}
        stats.update({"algo/n_traj": float(n), "algo/nfe": float(n * T), "algo/reward_mean": float("nan")})
        return stats

    # --- rollouts with the current policy for reward-aware baselines ---
    x1 = torch.randn(n, d, generator=ctx.generator, device=device)
    x0 = sample_ode(ctx.model, x1, ts, method=str(cfg.get("rollout_method", "euler")))[0].detach()
    R = ctx.reward(x0).reshape(B, G)
    stats = {}
    if name == "rft":
        top_frac = float(cfg.get("top_frac", 1.0 / G))
        k = max(1, int(round(top_frac * G)))
        sel = torch.topk(R, k, dim=1).indices  # (B,k)
        flat_idx = (torch.arange(B, device=device)[:, None] * G + sel).reshape(-1)
        x_sel = x0[flat_idx]
        for _ in range(inner):
            per = _flow_matching_loss(ctx.model, x_sel, ctx.generator, adaptive=bool(cfg.get("adaptive_weight", False)))
            loss = per.mean()
            ctx.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = grad_norm_and_clip(ctx.model.parameters(), float(cfg.get("grad_clip", 1.0)))
            ctx.optimizer.step()
            stats = {"algo/loss": float(loss), "algo/grad_norm": gn, "algo/top_k": float(k)}
        stats["algo/selected_reward_mean"] = float(R.topk(k, dim=1).values.mean())
    elif name == "rwr":
        tau = float(cfg.get("tau", 0.5))
        w = torch.softmax((R - R.mean(dim=1, keepdim=True)) / max(tau, 1e-6), dim=1)
        w_flat = (w * G).reshape(-1)  # mean weight ~ 1 per sample
        for _ in range(inner):
            per = _flow_matching_loss(ctx.model, x0, ctx.generator, adaptive=bool(cfg.get("adaptive_weight", False)))
            loss = (w_flat * per).mean()
            ctx.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = grad_norm_and_clip(ctx.model.parameters(), float(cfg.get("grad_clip", 1.0)))
            ctx.optimizer.step()
            stats = {"algo/loss": float(loss), "algo/grad_norm": gn, "algo/tau": tau}
        stats["algo/weight_max_frac"] = float(w.max())
    elif name == "refl":
        if not ctx.reward.differentiable:
            raise ValueError("ReFL requires a differentiable reward")
        back_steps = int(cfg.get("back_steps", T))
        assert 1 <= back_steps <= T
        x = x1
        with torch.no_grad():
            for i in range(T - back_steps):
                t = float(ts[i].item())
                s = float(ts[i + 1].item())
                x = x - (t - s) * ctx.model(x, ts[i])
        x = x.detach()
        for i in range(T - back_steps, T):
            t = float(ts[i].item())
            s = float(ts[i + 1].item())
            x = x - (t - s) * ctx.model(x, ts[i])
        x0_graph = x
        rew = ctx.reward(x0_graph)
        loss = -rew.mean()
        ctx.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gn = grad_norm_and_clip(ctx.model.parameters(), float(cfg.get("grad_clip", 1.0)))
        ctx.optimizer.step()
        stats = {
            "algo/loss": float(loss),
            "algo/grad_norm": gn,
            "algo/reward_mean": float(rew.detach().mean()),
            "algo/back_steps": float(back_steps),
        }
    else:
        raise ValueError(name)

    R_flat = R.reshape(-1)
    stats.setdefault("algo/reward_mean", float(R.mean()))
    stats["algo/reward_batch_std"] = float(R_flat.std())
    stats["algo/reward_raw_mean"] = float(ctx.reward.raw(x0).mean())
    stats["algo/n_traj"] = float(n)
    stats["algo/nfe"] = float(n * T)
    return stats
