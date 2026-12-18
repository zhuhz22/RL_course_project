"""Unified RL trainer for the toy diffusion training ground.

Supported algorithms (cfg.algo.name):
  flow_grpo, diffusion_nft, diffusion_art, rft, rwr, refl, continue_pretrain
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch

from .algorithms import RLCtx, run_iteration
from .eval_utils import eval_model, make_eval_bank
from .models import build_model
from .rewards import build_reward
from .tasks import build_task
from .utils import (
    JsonlLogger,
    TBLogger,
    apply_overrides,
    copy_model,
    count_params,
    get_device,
    load_config,
    load_model_state,
    make_generator,
    make_run_dir,
    save_checkpoint,
    save_config,
    set_seed,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    p.add_argument("--tag", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--output_dir", default=None)
    return p.parse_args(argv)


def _lr_at(cfg, it: int) -> float:
    base = float(cfg.train.get("lr", 1e-4))
    warmup = int(cfg.train.get("warmup_iters", 0))
    total = int(cfg.train.get("iterations", 1))
    if warmup > 0 and it <= warmup:
        return base * it / warmup
    sched = str(cfg.train.get("lr_schedule", "constant"))
    if sched == "cosine":
        prog = min(1.0, max(0.0, (it - warmup) / max(1, total - warmup)))
        return base * (0.5 * (1.0 + math.cos(math.pi * prog)))
    return base


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    apply_overrides(cfg, args.set)
    device = get_device(args.device or cfg.get("device", "cuda"))
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    algo_name = str(cfg.algo.name)
    task = build_task(cfg.task)
    model = build_model(cfg.model, task.dim).to(device)
    init_ckpt = cfg.get("init_ckpt", None)
    if init_ckpt is None:
        raise ValueError("cfg.init_ckpt is required for RL runs (use the underfit pretrain checkpoint)")
    payload = load_model_state(model, init_ckpt, map_location=device)
    print(f"[rl] algo={algo_name} task={task.describe()}")
    print(f"[rl] init_ckpt={init_ckpt} (step={payload.get('step') if isinstance(payload, dict) else '?'})")
    print(f"[rl] params={count_params(model)/1e6:.3f}M")

    reward = build_reward(
        cfg.reward,
        task,
        device,
        group_size=int(cfg.algo.get("group_size", 8)),
    )
    print(f"[rl] reward={reward.describe()}")

    ref_model = copy_model(model) if algo_name == "flow_grpo" else None
    old_model = copy_model(model) if algo_name == "diffusion_nft" else None

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.train.get("lr", 1e-4)),
        weight_decay=float(cfg.train.get("weight_decay", 0.0)),
        betas=(0.9, 0.99),
    )

    tag = args.tag or f"rl_{algo_name}_{task.name}_{cfg.reward.name}"
    out_base = Path(args.output_dir or cfg.get("output_dir", "outputs"))
    run_dir = make_run_dir(out_base, tag, seed)
    save_config(cfg, run_dir / "config.yaml")
    jsonl = JsonlLogger(run_dir / "metrics.jsonl")
    tb = TBLogger(run_dir / "tb")
    print(f"[rl] run_dir={run_dir}")

    eval_samples = int(cfg.train.get("eval_samples", 1024))
    eval_steps = int(cfg.train.get("eval_steps", 10))
    eval_eta = float(cfg.train.get("eval_eta", 0.5))
    bank = make_eval_bank(task, eval_samples, seed + 202, device)
    gen = make_generator(seed + 303, device)
    state: dict = {}

    # ---- baseline (iteration 0) --------------------------------------
    base_metrics = eval_model(
        model, task, bank, steps=eval_steps, eta=eval_eta, reward_fn=reward
    )
    row = {"iteration": 0, "samples": 0, "nfe": 0, "wall_s": 0.0}
    row.update({f"eval/{k}": v for k, v in base_metrics.items()})
    jsonl.log(row)
    tb.log(row, 0)
    print(f"[eval 0] reward={base_metrics.get('ode_reward_mean', float('nan')):.4f} "
          f"w2_target={base_metrics['ode_w2_target']:.4f} ode_sde_w2={base_metrics['ode_sde_w2']:.4f}")

    iterations = int(cfg.train["iterations"])
    eval_every = int(cfg.train.get("eval_every", 25))
    save_every = int(cfg.train.get("save_every", 100))
    log_every = int(cfg.train.get("log_every", 1))
    t0 = time.time()
    samples = 0
    nfe = 0

    for it in range(1, iterations + 1):
        model.train()
        lr = _lr_at(cfg, it)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        ctx = RLCtx(
            model=model,
            optimizer=optimizer,
            cfg=cfg,
            task=task,
            reward=reward,
            device=device,
            generator=gen,
            iteration=it,
            global_samples=samples,
            global_nfe=nfe,
            ref_model=ref_model,
            old_model=old_model,
            state=state,
        )
        stats = run_iteration(ctx)
        samples += int(stats.get("algo/n_traj", 0))
        nfe += int(stats.get("algo/nfe", 0))

        if it % log_every == 0:
            row = {
                "iteration": it,
                "samples": samples,
                "nfe": nfe,
                "wall_s": time.time() - t0,
                "lr": lr,
            }
            row.update(stats)
            jsonl.log(row)
            tb.log(row, it, prefix="train/")

        if (it % eval_every == 0) or it == iterations:
            metrics = eval_model(
                model, task, bank, steps=eval_steps, eta=eval_eta, reward_fn=reward
            )
            row = {"iteration": it, "samples": samples, "nfe": nfe, "wall_s": time.time() - t0}
            row.update({f"eval/{k}": v for k, v in metrics.items()})
            jsonl.log(row)
            tb.log(row, it)
            r = metrics.get("ode_reward_mean", float("nan"))
            print(
                f"[eval {it}] samples={samples} reward={r:.4f} "
                f"w2_target={metrics['ode_w2_target']:.4f} "
                f"ode_sde_w2={metrics['ode_sde_w2']:.4f} "
                f"mean_norm={metrics['ode_mean_norm']:.3f} radius={metrics['ode_radius_mean']:.3f}"
            )

        if it % save_every == 0 or it == iterations:
            save_checkpoint(
                run_dir / "last.pt",
                model,
                optimizer=optimizer,
                step=it,
                cfg=cfg,
                extra={"samples": samples, "nfe": nfe},
            )
            save_checkpoint(run_dir / f"ckpt_iter{it}.pt", model, step=it, cfg=cfg,
                            extra={"samples": samples, "nfe": nfe})

    # final evaluation with higher solver accuracy
    final_steps = int(cfg.train.get("final_eval_steps", 40))
    metrics = eval_model(model, task, bank, steps=final_steps, eta=eval_eta, reward_fn=reward)
    row = {"iteration": iterations, "samples": samples, "nfe": nfe, "wall_s": time.time() - t0, "final_eval": 1}
    row.update({f"final/{k}": v for k, v in metrics.items()})
    jsonl.log(row)
    tb.log(row, iterations)
    save_checkpoint(run_dir / "final.pt", model, optimizer=optimizer, step=iterations, cfg=cfg,
                    extra={"samples": samples, "nfe": nfe})
    tb.close()
    print(
        f"[done] {algo_name} {task.name} reward={metrics.get('ode_reward_mean', float('nan')):.4f} "
        f"w2_target={metrics['ode_w2_target']:.4f} ode_sde_w2={metrics['ode_sde_w2']:.4f} "
        f"-> {run_dir}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
