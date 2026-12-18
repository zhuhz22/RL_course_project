"""Evaluate a list of checkpoints on a task (no training).

Example:
    PYTHONPATH=. python scripts/eval_checkpoints.py \
        --run outputs/pretrain_sphere_r1/seed0 \
        --steps 100 400 500 1000 \
        --T 40 100 --reward linear_unit
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from diffusion_rl.eval_utils import eval_model, make_eval_bank
from diffusion_rl.models import build_model
from diffusion_rl.rewards import build_reward
from diffusion_rl.tasks import build_task
from diffusion_rl.utils import load_checkpoint, load_config, load_model_state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="pretrain run dir (contains ckpt_step*.pt and config.yaml)")
    p.add_argument("--steps", nargs="+", type=int, required=True)
    p.add_argument("--T", nargs="+", type=int, default=[40, 100])
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--reward", default="linear_unit")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    run = Path(args.run)
    cfg = load_config(run / "config.yaml")
    task = build_task(cfg.task)
    reward = build_reward({"name": args.reward}, task, args.device, group_size=8)
    bank = make_eval_bank(task, args.n, args.seed + 202, args.device)
    model = build_model(cfg.model, task.dim).to(args.device)
    print(f"task={task.describe()} reward={reward.name}")
    hdr = "step    " + "  ".join([f"T{T}: w2 / radius / meannorm" for T in args.T])
    print(hdr)
    for step in args.steps:
        ck = run / (f"ckpt_step{step}.pt" if step > 0 else "final.pt")
        if not ck.exists():
            print(f"{step:7d}  (missing {ck.name})")
            continue
        load_model_state(model, ck, map_location=args.device)
        cells = []
        for T in args.T:
            m = eval_model(model, task, bank, steps=T, eta=0.495, reward_fn=reward, compute_sde=False)
            extra = ""
            if "ode_mode_entropy_norm" in m:
                extra = f"/cov{m['ode_mode_entropy_norm']:.2f}"
            cells.append(
                f"{m['ode_w2_target']:.4f} / {m['ode_radius_mean']:.2f} / {m['ode_mean_norm']:.3f}{extra}"
            )
        print(f"{step:7d}  " + "   ".join(cells))


if __name__ == "__main__":
    main()
