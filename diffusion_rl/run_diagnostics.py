"""Run diffusion-consistency diagnostics on a checkpoint.

Usage:
    PYTHONPATH=. python -m diffusion_rl.run_diagnostics \
        --ckpt outputs/rl/.../final.pt --out_dir outputs/diagnostics
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from .diagnostics import (
    analytic_probe_validation,
    ode_sde_sweep,
    probe_consistency,
    train_flow_probe,
)
from .eval_utils import eval_model, make_eval_bank
from .flow import make_time_grid, sample_ode
from .metrics import sliced_wasserstein2
from .models import build_model
from .rewards import build_reward
from .tasks import build_task
from .utils import load_checkpoint, load_config, load_model_state, set_seed


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config", default=None, help="override config (defaults to ckpt config)")
    p.add_argument("--out_dir", default="outputs/diagnostics")
    p.add_argument("--tag", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_gap", type=int, default=512)
    p.add_argument("--n_eval", type=int, default=1024)
    p.add_argument("--n_probe", type=int, default=16384)
    p.add_argument("--probe_steps", type=int, default=3000)
    p.add_argument("--probe_endpoint_steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reward", default=None, help="reward name if the ckpt config has none")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    payload = load_checkpoint(args.ckpt, map_location="cpu")
    cfg = load_config(args.config) if args.config else payload.get("config")
    if cfg is None:
        raise ValueError("no config found; pass --config")
    from .utils import DotDict, _wrap

    if not isinstance(cfg, DotDict):
        cfg = _wrap(cfg)
    set_seed(args.seed)
    device = args.device

    task = build_task(cfg.task)
    model = build_model(cfg.model, task.dim).to(device)
    load_model_state(model, args.ckpt, map_location=device)
    reward_cfg = cfg.get("reward", None)
    if reward_cfg is None or args.reward is not None:
        reward_cfg = {"name": args.reward or "linear_unit"}
    reward = build_reward(reward_cfg, task, device, group_size=int(cfg.get("algo", {}).get("group_size", 8)))
    print(f"[diag] ckpt={args.ckpt}")
    print(f"[diag] task={task.describe()} reward={reward.name}")

    tag = args.tag or Path(args.ckpt).parent.name + "_" + Path(args.ckpt).stem
    out_dir = Path(args.out_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {"ckpt": str(args.ckpt), "task": task.describe(), "reward": reward.describe()}

    # 1. endpoint evaluation at moderate / high accuracy
    eval_bank = make_eval_bank(task, args.n_eval, args.seed + 202, device)
    ref_model = None
    init_ckpt = cfg.get("init_ckpt", None)
    if init_ckpt and Path(init_ckpt).exists():
        ref_model = build_model(cfg.model, task.dim).to(device)
        load_model_state(ref_model, init_ckpt, map_location=device)
    for steps in (40, 100):
        m = eval_model(
            model, task, eval_bank, steps=steps, eta=float(cfg.get("train", {}).get("eval_eta", 0.495)),
            reward_fn=reward,
        )
        if ref_model is not None:
            ts = make_time_grid(steps, device)
            x_cur, _ = sample_ode(model, eval_bank["x1"], ts)
            x_ref_run, _ = sample_ode(ref_model, eval_bank["x1"], ts)
            m["ref_w2"] = sliced_wasserstein2(x_cur, x_ref_run, 64)
            m["ref_reward_mean"] = float(reward(x_ref_run).mean())
            m["ref_radius_mean"] = float(x_ref_run.norm(dim=1).mean())
            m["ref_mean_norm"] = float(x_ref_run.mean(dim=0).norm())
        results[f"eval_T{steps}"] = m

    # 2. ODE vs SDE sweep
    gap_bank = make_eval_bank(task, args.n_gap, args.seed + 303, device)
    print(f"[diag] ODE/SDE sweep (n={args.n_gap}) ...")
    results["ode_sde_sweep"] = ode_sde_sweep(
        model, gap_bank, task, reward, device=device, seed=args.seed
    )

    # 3. forward-velocity probe trained on the model's own endpoints
    print(f"[diag] sampling {args.n_probe} endpoints for the probe ...")
    g = torch.Generator(device=torch.device(device).type).manual_seed(args.seed + 909)
    x1_probe = torch.randn(args.n_probe, task.dim, generator=g, device=device)
    ts_probe = make_time_grid(args.probe_endpoint_steps, device)
    endpoints, _ = sample_ode(model, x1_probe, ts_probe)
    print("[diag] training forward-velocity probe ...")
    probe, probe_loss = train_flow_probe(
        endpoints, task, device=device, steps=args.probe_steps, seed=args.seed, verbose=True
    )
    results["probe_train_loss"] = probe_loss
    print("[diag] probe consistency on model states ...")
    results["probe_consistency"] = probe_consistency(
        model, probe, gap_bank, task, device=device, seed=args.seed
    )

    # 4. validate the probe estimator against an analytic velocity if available
    if getattr(task, "has_analytic_velocity", False):
        print("[diag] validating probe against analytic velocity ...")
        g2 = torch.Generator(device=torch.device(device).type).manual_seed(args.seed + 808)
        task_eps = task.sample(args.n_probe, generator=g2, device=device)
        probe_task, probe_task_loss = train_flow_probe(
            task_eps, task, device=device, steps=args.probe_steps, seed=args.seed + 1, verbose=False
        )
        results["task_probe_loss"] = probe_task_loss
        results["probe_analytic_validation"] = analytic_probe_validation(
            probe_task, task, nsamples=min(2048, args.n_gap * 4), device=device, seed=args.seed
        )

    with open(out_dir / "diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[diag] wrote {out_dir/'diagnostics.json'}")

    # compact summary
    print("\n== endpoint ==")
    for steps in (40, 100):
        r = results[f"eval_T{steps}"]
        print(
            f"T={steps}: reward={r.get('ode_reward_mean', float('nan')):.4f} "
            f"w2_target={r['ode_w2_target']:.4f} ode_sde_w2={r['ode_sde_w2']:.4f} "
            f"radius={r['ode_radius_mean']:.3f}+-{r['ode_radius_std']:.3f}"
        )
    print("\n== ODE/SDE gap vs T (endpoint) ==")
    for rec in results["ode_sde_sweep"]:
        print(
            f"T={rec['T']:3d} eta={rec['eta']:.2f}  w2(ode,sde)={rec['ode_sde_w2_endpoint']:.4f}  "
            f"w2(ode,target)={rec['ode_w2_target']:.4f}"
        )
    print("\n== probe consistency (e = v_probe - v_model) ==")
    for rec in results["probe_consistency"]:
        print(
            f"t={rec['t']:.2f}  e_rel(marg)={rec['e_rel_marginal']:.3f}  cos={rec['cos_marginal']:.3f}  "
            f"e_rel(traj)={rec['e_rel_traj']:.3f}"
        )
    if "probe_analytic_validation" in results:
        print("\n== probe vs analytic velocity ==")
        for rec in results["probe_analytic_validation"]:
            print(f"t={rec['t']:.2f} rel_err={rec['rel_err']:.3f} cos={rec['cos']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
