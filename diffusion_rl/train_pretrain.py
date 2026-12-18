"""Pretrain a small rectified-flow model from scratch on a toy task.

The goal is *deliberate underfitting*: we save intermediate checkpoints so
that RL runs can start from a model that has learned part of the structure
but is not fully trained. A longer run serves as the "can the model learn
this task at all" control.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .eval_utils import eval_model, make_eval_bank
from .flow import forward_noise, make_time_grid
from .models import build_model
from .tasks import build_task
from .utils import (
    JsonlLogger,
    TBLogger,
    apply_overrides,
    count_params,
    get_device,
    grad_norm_and_clip,
    load_config,
    make_generator,
    make_lr_scheduler,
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


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    apply_overrides(cfg, args.set)
    device = get_device(args.device or cfg.get("device", "cuda"))
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    task = build_task(cfg.task)
    model = build_model(cfg.model, task.dim).to(device)
    tcfg = cfg.train

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg.get("lr", 1e-3)),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
        betas=(0.9, 0.99),
    )
    total_steps = int(tcfg["steps"])
    sched = make_lr_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup=int(tcfg.get("warmup_steps", 0)),
        schedule=str(tcfg.get("lr_schedule", "constant")),
    )

    tag = args.tag or f"pretrain_{task.name}"
    out_base = Path(args.output_dir or cfg.get("output_dir", "outputs"))
    run_dir = make_run_dir(out_base, tag, seed)
    save_config(cfg, run_dir / "config.yaml")
    jsonl = JsonlLogger(run_dir / "metrics.jsonl")
    tb = TBLogger(run_dir / "tb")

    print(f"[pretrain] task={task.describe()}")
    print(f"[pretrain] params={count_params(model)/1e6:.3f}M  run_dir={run_dir}")
    print(f"[pretrain] seed={seed} steps={total_steps} batch={tcfg['batch_size']}")

    # Fixed banks for validation and sampling eval
    g_val = make_generator(seed + 101, device)
    n_val = int(tcfg.get("eval_batch", 2048))
    d = task.dim
    x0_val = task.sample(n_val, generator=g_val, device=device)
    eps_val = torch.randn(n_val, d, generator=g_val, device=device)
    t_val = torch.rand(n_val, generator=g_val, device=device)
    eval_bank = make_eval_bank(task, int(tcfg.get("eval_samples", 2048)), seed + 202, device)
    ts_eval = make_time_grid(int(tcfg.get("eval_steps", 10)), device)

    g_train = make_generator(seed + 303, device)
    batch = int(tcfg["batch_size"])
    t_sampling = str(tcfg.get("t_sampling", "uniform"))
    t_power = float(tcfg.get("t_power", 2.0))
    loss_space = str(tcfg.get("loss_space", "velocity"))
    log_every = int(tcfg.get("log_every", 50))
    eval_every = int(tcfg.get("eval_every", 1000))
    save_every = int(tcfg.get("save_every", 2000))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    save_at = set(int(s) for s in tcfg.get("save_at", []))

    t0 = time.time()
    losses = []
    for step in range(1, total_steps + 1):
        model.train()
        x0 = task.sample(batch, generator=g_train, device=device)
        eps = torch.randn(batch, d, generator=g_train, device=device)
        if t_sampling == "uniform":
            t = torch.rand(batch, generator=g_train, device=device)
        elif t_sampling == "logit_normal":
            t = torch.sigmoid(torch.randn(batch, generator=g_train, device=device) * 1.0)
        elif t_sampling == "power":
            t = torch.rand(batch, generator=g_train, device=device) ** t_power
        else:
            raise ValueError(t_sampling)
        x_t = forward_noise(x0, t, eps)
        target = eps - x0
        pred = model(x_t, t)
        if loss_space == "x0":
            pred_x0 = x_t - t[:, None] * pred
            loss = F.mse_loss(pred_x0, x0)
        elif loss_space == "velocity":
            loss = F.mse_loss(pred, target)
        else:
            raise ValueError(loss_space)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gn = grad_norm_and_clip(model.parameters(), grad_clip)
        optimizer.step()
        if sched is not None:
            sched.step()
        losses.append(float(loss))

        if step % log_every == 0:
            row = {
                "step": step,
                "loss": sum(losses) / len(losses),
                "loss_per_dim": sum(losses) / len(losses) / d,
                "grad_norm": gn,
                "lr": optimizer.param_groups[0]["lr"],
                "wall_s": time.time() - t0,
            }
            losses = []
            jsonl.log(row)
            tb.log(row, step, prefix="train/")
            print(f"[{step}/{total_steps}] loss/dim={row['loss_per_dim']:.4f} gn={gn:.2f} t={row['wall_s']:.1f}s")

        do_eval = (step % eval_every == 0) or step == total_steps
        do_save = (step % save_every == 0) or step in save_at
        if do_eval:
            model.eval()
            with torch.no_grad():
                x_t_val = forward_noise(x0_val, t_val, eps_val)
                pred_val = model(x_t_val, t_val)
                val_loss_v = F.mse_loss(pred_val, eps_val - x0_val)
                val_loss_x0 = F.mse_loss(x_t_val - t_val[:, None] * pred_val, x0_val)
            val_loss = val_loss_x0 if loss_space == "x0" else val_loss_v
            metrics = eval_model(
                model,
                task,
                eval_bank,
                steps=int(tcfg.get("eval_steps", 10)),
                eta=float(tcfg.get("eval_eta", 0.5)),
                generator=None,
            )
            row = {
                "step": step,
                "val_loss": float(val_loss),
                "val_loss_per_dim": float(val_loss) / d,
                "val_loss_v": float(val_loss_v),
                "val_loss_x0": float(val_loss_x0),
            }
            row.update(metrics)
            jsonl.log(row)
            tb.log(row, step, prefix="eval/")
            print(
                f"[eval {step}] val/dim={row['val_loss_per_dim']:.4f} "
                f"ode_w2_target={row['ode_w2_target']:.4f} "
                f"radius={row['ode_radius_mean']:.3f}+-{row['ode_radius_std']:.3f} "
                f"mean_norm={row['ode_mean_norm']:.3f} "
                f"ode_sde_w2={row.get('ode_sde_w2', -1):.4f}"
            )
        if do_save:
            save_checkpoint(run_dir / f"ckpt_step{step}.pt", model, step=step, cfg=cfg)
            save_checkpoint(run_dir / "last.pt", model, step=step, cfg=cfg)

    # final save
    save_checkpoint(run_dir / "final.pt", model, step=total_steps, cfg=cfg)
    tb.close()
    print(f"[pretrain] done in {time.time()-t0:.1f}s -> {run_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
