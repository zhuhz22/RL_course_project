"""Aggregate RL run metrics and produce comparison plots.

Usage:
    PYTHONPATH=. python -m diffusion_rl.plot_results --root outputs/rl_main --out outputs/figures/main_sphere

Scans <root>/<tag>/seed*/metrics.jsonl, reads each run's config.yaml to label
task / reward / algorithm, aggregates across seeds, and writes:
    summary.csv        all eval rows (long format)
    final_summary.csv  last eval per run
    reward.png         eval reward vs generated samples
    base_reward.png    base (pre-penalty) reward vs samples (if logged)
    radius.png         sample radius vs samples
    mean_norm.png      ||E[x]|| vs samples
    ode_sde_gap.png    ODE-vs-SDE W2 gap vs samples
    w2_target.png      W2 to target samples vs samples
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml


def load_runs(root: Path) -> pd.DataFrame:
    rows = []
    for run_dir in sorted(glob.glob(str(root / "*" / "seed*"))):
        cfg_path = Path(run_dir) / "config.yaml"
        metrics_path = Path(run_dir) / "metrics.jsonl"
        if not cfg_path.exists() or not metrics_path.exists():
            continue
        cfg = yaml.safe_load(open(cfg_path))
        task = cfg.get("task", {}).get("name", "?")
        reward = cfg.get("reward", {}).get("name", "?")
        pen = cfg.get("reward", {}).get("penalty_lam", 0.0)
        algo = cfg.get("algo", {}).get("name", "?")
        seed = int(cfg.get("seed", 0))
        run = Path(run_dir).name
        for line in open(metrics_path):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "eval/ode_reward_mean" not in r and "final/ode_reward_mean" not in r:
                continue
            prefix = "final/" if "final/ode_reward_mean" in r else "eval/"

            def g(key, default=float("nan")):
                return r.get(prefix + key, r.get("eval/" + key, default))

            rows.append(
                {
                    "tag": Path(run_dir).parent.name,
                    "run": run,
                    "seed": seed,
                    "task": task,
                    "reward": reward,
                    "penalty_lam": pen,
                    "algo": algo,
                    "iteration": r.get("iteration"),
                    "samples": r.get("samples"),
                    "nfe": r.get("nfe"),
                    "is_final": prefix == "final/",
                    "reward_mean": g("ode_reward_mean"),
                    "base_reward_raw": g("ode_base_reward_raw_mean"),
                    "reward_raw": g("ode_reward_raw_mean"),
                    "w2_target": g("ode_w2_target"),
                    "ode_sde_w2": g("ode_sde_w2"),
                    "radius": g("ode_radius_mean"),
                    "radius_std": g("ode_radius_std"),
                    "mean_norm": g("ode_mean_norm"),
                    "participation_ratio": g("ode_participation_ratio"),
                    "mode_entropy": g("ode_mode_entropy_norm"),
                    "xy_radius": g("ode_ring_xy_radius_mean"),
                    "xy_radius_std": g("ode_ring_xy_radius_std"),
                }
            )
    return pd.DataFrame(rows)


def plot_metric(df, metric, out_path, title, ylabel, per_reward: bool = True):
    """Plot one metric. With per_reward=True also writes one figure per reward."""
    if metric not in df.columns or df[metric].isna().all():
        print(f"[plot] skip {metric}: no data")
        return

    def _draw(grouped, path, group_title=None):
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        for label, sub in grouped:
            if sub[metric].isna().all():
                continue
            grp = sub.groupby("samples")[metric]
            mean = grp.mean()
            std = grp.std()
            ax.plot(mean.index, mean.values, marker="o", ms=3, label=label)
            if std.notna().any():
                ax.fill_between(mean.index, mean - std, mean + std, alpha=0.15)
        ax.set_xlabel("generated samples")
        ax.set_ylabel(ylabel)
        ax.set_title(title if group_title is None else f"{title} — {group_title}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f"[plot] wrote {path}")

    # combined view
    combined = []
    for (reward, pen, algo), sub in df.groupby(["reward", "penalty_lam", "algo"]):
        label = f"{reward}{'' if not pen else f'[pen={pen}]'} / {algo}"
        combined.append((label, sub))
    _draw(combined, out_path)

    if per_reward:
        for (reward, pen), sub_r in df.groupby(["reward", "penalty_lam"]):
            grouped = [(algo, sub) for algo, sub in sub_r.groupby("algo")]
            name = f"{metric}__{reward}" + (f"_pen{pen}" if pen else "")
            _draw(grouped, out_path.parent / f"{name}.png", f"{reward} (pen={pen})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else Path("outputs/figures") / root.name
    out.mkdir(parents=True, exist_ok=True)

    df = load_runs(root)
    if df.empty:
        raise SystemExit(f"no runs found under {root}")
    # record eval step counts for labeling (read from the first run config)
    first_cfg = None
    for cfg_path in glob.glob(str(root / "*" / "seed*" / "config.yaml")):
        first_cfg = yaml.safe_load(open(cfg_path))
        break
    eval_steps = int(first_cfg.get("train", {}).get("eval_steps", 40)) if first_cfg else 40
    final_steps = int(first_cfg.get("train", {}).get("final_eval_steps", 100)) if first_cfg else 100
    df = df.sort_values(["reward", "algo", "seed", "samples"])
    df.to_csv(out / "summary.csv", index=False)

    # Two distinct summaries:
    #   eval:   last in-training evaluation (T=train.eval_steps, default 40)
    #   final:  the final high-accuracy evaluation (T=final_eval_steps, default 100)
    keys = ["reward", "penalty_lam", "algo", "seed"]
    last_eval = df[~df["is_final"]].sort_values("samples").groupby(keys).tail(1).copy()
    last_eval["source"] = f"eval_T{eval_steps}"
    final_rows = df[df["is_final"]].copy()
    final_rows["source"] = f"final_T{final_steps}"
    summary = pd.concat([last_eval, final_rows], ignore_index=True)
    cols = ["tag", "reward", "penalty_lam", "algo", "seed", "source", "samples",
            "reward_mean", "base_reward_raw", "radius", "mean_norm", "ode_sde_w2", "w2_target",
            "mode_entropy", "xy_radius"]
    summary[[c for c in cols if c in summary.columns]].to_csv(out / "final_summary.csv", index=False)

    print("\n== summary by source (mean over seeds) ==")
    agg = summary.groupby(["reward", "penalty_lam", "algo", "source"]).agg(
        reward=("reward_mean", "mean"), reward_std=("reward_mean", "std"),
        base=("base_reward_raw", "mean"), radius=("radius", "mean"),
        meannorm=("mean_norm", "mean"), gap=("ode_sde_w2", "mean"),
        w2=("w2_target", "mean"), n=("seed", "count"),
    )
    print(agg.round(4).to_string())

    # use eval rows only for curves (drop duplicate final rows)
    curve = df[~df["is_final"]].copy()
    plot_metric(curve, "reward_mean", out / "reward.png",
                "eval reward (penalized objective)", "reward")
    plot_metric(curve, "base_reward_raw", out / "base_reward.png",
                "eval base reward (raw, penalty removed)", "raw reward")
    plot_metric(curve, "radius", out / "radius.png", "sample radius", "||x|| mean")
    if curve["xy_radius"].notna().any():
        plot_metric(curve, "xy_radius", out / "xy_radius.png",
                    "ring-plane radius ||x_{1:2}||", "ring radius")
    plot_metric(curve, "mean_norm", out / "mean_norm.png", "||E[x]||", "mean norm")
    plot_metric(curve, "ode_sde_w2", out / "ode_sde_gap.png",
                "ODE vs SDE endpoint W2", "W2")
    plot_metric(curve, "w2_target", out / "w2_target.png", "W2 to target samples", "W2")
    plot_metric(curve, "participation_ratio", out / "participation_ratio.png",
                "covariance participation ratio", "PR")
    if curve["mode_entropy"].notna().any():
        plot_metric(curve, "mode_entropy", out / "mode_entropy.png",
                    "mode entropy (normalized)", "entropy")


if __name__ == "__main__":
    main()
