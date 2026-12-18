"""Diffusion-consistency diagnostics.

Two complementary measurements:

1. Sampling-path consistency: run the PF-ODE and the reverse SDE of the
   *same* model from the same latents and compare their marginals at
   intermediate times and at the endpoint. In continuous time these
   coincide for a valid score/velocity field, so any gap that survives
   as the step size shrinks is a structural inconsistency.

2. Forward-velocity probe: estimate the true forward velocity field
   v_fwd(x,t) = E[eps - x0 | x_t=x] induced by the model's *own* endpoint
   distribution p_theta (by regressing on freshly forward-noised
   endpoints), then compare it with the model's v_theta at the same
   states. This is the forward-reverse gap 'e' of DiffusionART; it is
   zero iff v_theta is a valid velocity field for its own samples.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from .flow import forward_noise, make_time_grid, noise_bank, sample_ode, sample_sde
from .metrics import distribution_stats, reward_summary, sliced_wasserstein2
from .models import build_model
from .utils import make_generator


@torch.no_grad()
def ode_sde_sweep(
    model,
    bank: dict,
    task,
    reward_fn,
    T_list=(5, 10, 20, 40, 100, 200),
    etas=(0.5, 1.0),
    snapshot_times=(0.75, 0.5, 0.25),
    n_dirs: int = 64,
    seed: int = 0,
    device: str = "cuda",
) -> list[dict]:
    """Compare ODE vs SDE marginals as a function of step count and eta."""
    model.eval()
    x1 = bank["x1"]
    n, d = x1.shape
    x_ref = bank["x_ref"]
    records = []
    for T in T_list:
        ts = make_time_grid(T, device)
        snap_t = {}
        for tt in snapshot_times:
            idx = int(torch.argmin((ts - float(tt)).abs()).item())
            if idx not in snap_t:
                snap_t[idx] = float(ts[idx].item())
        ode_x0, ode_snaps = sample_ode(model, x1, ts, snapshot_indices=set(snap_t))
        for eta in etas:
            g = make_generator(seed + 17 * T + int(100 * eta), torch.device(device))
            sde = sample_sde(model, x1, ts, eta, generator=g, snapshot_indices=set(snap_t))
            rec = {
                "T": int(T),
                "eta": float(eta),
                "ode_w2_target": sliced_wasserstein2(ode_x0, x_ref, n_dirs),
                "sde_w2_target": sliced_wasserstein2(sde["x0"], x_ref, n_dirs),
                "ode_sde_w2_endpoint": sliced_wasserstein2(ode_x0, sde["x0"], n_dirs),
            }
            if reward_fn is not None:
                rec.update({f"ode_{k}": v for k, v in reward_summary(reward_fn(ode_x0)).items()})
                rec.update({f"sde_{k}": v for k, v in reward_summary(reward_fn(sde["x0"])).items()})
            for idx, tt in snap_t.items():
                a = ode_snaps[idx]
                b = sde["snaps"][idx]
                rec[f"w2_ode_sde_t{tt:.3f}"] = sliced_wasserstein2(a, b, n_dirs)
                # forward-noised endpoint distributions of this model, at time tt
                eps = noise_bank(n, d, seed=9000 + 131 * T + int(1000 * tt), device=device,
                                 dtype=x1.dtype)
                fwd_ode = forward_noise(ode_x0, tt, eps)
                fwd_sde = forward_noise(sde["x0"], tt, eps)
                fwd_target = forward_noise(x_ref, tt, eps)
                rec[f"w2_ode_self_t{tt:.3f}"] = sliced_wasserstein2(a, fwd_ode, n_dirs)
                rec[f"w2_sde_self_t{tt:.3f}"] = sliced_wasserstein2(b, fwd_sde, n_dirs)
                rec[f"w2_ode_target_t{tt:.3f}"] = sliced_wasserstein2(a, fwd_target, n_dirs)
            records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Forward-velocity probe
# ---------------------------------------------------------------------------


def train_flow_probe(
    endpoints: torch.Tensor,
    task,
    device: str | torch.device = "cuda",
    steps: int = 3000,
    batch: int = 1024,
    lr: float = 1e-3,
    seed: int = 0,
    t_power: float = 2.0,
    model_cfg: Optional[dict] = None,
    verbose: bool = False,
):
    """Fit a fresh flow model to a fixed set of endpoints (estimates v_fwd)."""
    cfg = {"hidden": 256, "depth": 3, "time_dim": 64, "linear_skip": True}
    if model_cfg:
        cfg.update(dict(model_cfg))
    probe = build_model(cfg, task.dim).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=0.01)
    g = make_generator(seed + 555, torch.device(device))
    n = endpoints.shape[0]
    losses = []
    for step in range(steps):
        idx = torch.randint(0, n, (batch,), generator=g, device=device)
        x0 = endpoints[idx]
        t = torch.rand(batch, generator=g, device=device) ** t_power
        eps = torch.randn(batch, task.dim, generator=g, device=device)
        x_t = forward_noise(x0, t, eps)
        pred = probe(x_t, t)
        loss = F.mse_loss(pred, eps - x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()
        losses.append(float(loss))
        if verbose and (step + 1) % 500 == 0:
            print(f"  [probe] step {step+1}/{steps} loss {sum(losses[-100:])/len(losses[-100:]):.4f}")
    probe.eval()
    return probe, float(sum(losses[-100:]) / len(losses[-100:]))


@torch.no_grad()
def _probe_eval_states(probe, x_t, t_val):
    return probe(x_t, t_val)


@torch.no_grad()
def probe_consistency(
    model,
    probe,
    bank: dict,
    task,
    ts_snapshot=(0.9, 0.7, 0.5, 0.3, 0.1),
    T: int = 20,
    n_dirs: int = 64,
    seed: int = 0,
    device: str = "cuda",
) -> list[dict]:
    """Measure ||v_model - v_probe|| on (a) the model's forward marginal and
    (b) states visited along a model ODE trajectory."""
    model.eval()
    probe.eval()
    x1 = bank["x1"]
    n, d = x1.shape
    ts = make_time_grid(T, device)
    snap_idx = {}
    for tt in ts_snapshot:
        idx = int(torch.argmin((ts - float(tt)).abs()).item())
        snap_idx[idx] = float(ts[idx].item())
    x0_model, snaps = sample_ode(model, x1, ts, snapshot_indices=set(snap_idx))
    g = make_generator(seed + 4242, torch.device(device))
    eps_bank = torch.randn(n, d, generator=g, device=device)
    records = []
    for idx, t in snap_idx.items():
        t_tensor = torch.full((n,), t, device=device)
        # (a) states on the model's own forward marginal
        x_marg = forward_noise(x0_model, t, eps_bank)
        v_mod_m = model(x_marg, t_tensor)
        v_fwd_m = probe(x_marg, t_tensor)
        e_m = v_fwd_m - v_mod_m
        # (b) states visited by reverse sampling
        x_traj = snaps[idx]
        v_mod_t = model(x_traj, t_tensor)
        v_fwd_t = probe(x_traj, t_tensor)
        e_t = v_fwd_t - v_mod_t
        records.append(
            {
                "t": t,
                "e_rel_marginal": float(e_m.pow(2).mean().sqrt() / v_fwd_m.pow(2).mean().sqrt().clamp_min(1e-12)),
                "e_rms_marginal": float(e_m.pow(2).mean().sqrt()),
                "v_rms_marginal": float(v_fwd_m.pow(2).mean().sqrt()),
                "cos_marginal": float(F.cosine_similarity(v_mod_m, v_fwd_m, dim=-1).mean()),
                "e_rel_traj": float(e_t.pow(2).mean().sqrt() / v_fwd_t.pow(2).mean().sqrt().clamp_min(1e-12)),
                "e_rms_traj": float(e_t.pow(2).mean().sqrt()),
                "v_rms_traj": float(v_fwd_t.pow(2).mean().sqrt()),
                "cos_traj": float(F.cosine_similarity(v_mod_t, v_fwd_t, dim=-1).mean()),
                "w2_fwd_vs_traj": sliced_wasserstein2(x_marg, x_traj, n_dirs),
            }
        )
    return records


@torch.no_grad()
def analytic_probe_validation(
    probe,
    task,
    nsamples: int = 2048,
    ts=(0.9, 0.7, 0.5, 0.3, 0.1),
    seed: int = 0,
    device: str = "cuda",
) -> list[dict]:
    """On tasks with an analytic velocity, check the probe estimator itself."""
    av = task.analytic_velocity
    if av is None:
        return []
    g = make_generator(seed + 777, torch.device(device))
    x0 = task.sample(nsamples, generator=g, device=device)
    eps = torch.randn_like(x0)
    out = []
    for t in ts:
        x_t = forward_noise(x0, t, eps)
        v_true = av(x_t, t)
        v_probe = probe(x_t, torch.full((nsamples,), t, device=device))
        out.append(
            {
                "t": float(t),
                "rel_err": float((v_probe - v_true).pow(2).mean().sqrt() / v_true.pow(2).mean().sqrt().clamp_min(1e-12)),
                "cos": float(F.cosine_similarity(v_probe, v_true, dim=-1).mean()),
            }
        )
    return out
