"""KL-sweep analysis: beta vs reward / achieved KL / consistency gap / drift.

Usage:
    PYTHONPATH=. python -m diffusion_rl.analyze_kl \
        --runs outputs/rl_kl --diag outputs/diagnostics_kl --out outputs/figures/kl_sphere
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="outputs/rl_kl")
    p.add_argument("--diag", default="outputs/diagnostics_kl")
    p.add_argument("--out", default="outputs/figures/kl_sphere")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for cfg_path in sorted(glob.glob(str(Path(args.runs) / "kl_*" / "seed*" / "config.yaml"))):
        run_dir = Path(cfg_path).parent
        cfg = yaml.safe_load(open(cfg_path))
        beta = float(cfg.get("algo", {}).get("kl_beta", 0.0))
        seed = int(cfg.get("seed", 0))
        metrics = [json.loads(l) for l in open(run_dir / "metrics.jsonl") if l.strip()]
        evals = [r for r in metrics if "eval/ode_reward_mean" in r]
        finals = [r for r in metrics if "final/ode_reward_mean" in r]
        trains = [r for r in metrics if "algo/reward_mean" in r]
        if not evals:
            continue
        last_eval = evals[-1]
        last_train = trains[-1] if trains else {}
        fin = finals[-1] if finals else {}
        rows.append(
            {
                "beta": beta,
                "seed": seed,
                "run": run_dir.parent.name,
                "train_reward": last_train.get("algo/reward_mean"),
                "train_kl": last_train.get("algo/kl"),
                "eval_reward_T40": last_eval.get("eval/ode_reward_mean"),
                "eval_radius_T40": last_eval.get("eval/ode_radius_mean"),
                "eval_base_T40": last_eval.get("eval/ode_base_reward_raw_mean"),
                "eval_gap_T40": last_eval.get("eval/ode_sde_w2"),
                "final_reward_T100": fin.get("final/ode_reward_mean"),
                "final_gap_T100": fin.get("final/ode_sde_w2"),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no KL runs found")
    df = df.sort_values(["beta", "seed"])
    df.to_csv(out / "kl_runs.csv", index=False)

    # diagnostics (seed0 per beta)
    dmap = {}
    for path in glob.glob(str(Path(args.diag) / "*" / "diagnostics.json")):
        d = json.load(open(path))
        tag = Path(path).parent.name
        e = d.get("eval_T100", {})
        probe = d.get("probe_consistency", [])
        mid = [x for x in probe if abs(x.get("t", -1) - 0.5) < 0.06]
        hi = [x for x in probe if abs(x.get("t", -1) - 0.9) < 0.06]
        rec = {
            "diag_tag": tag,
            "reward_T100": e.get("ode_reward_mean"),
            "radius_T100": e.get("ode_radius_mean"),
            "ref_w2_T100": e.get("ref_w2"),
            "gap_T100": None,
            "gap_T200": None,
            "e_rel_0.5": mid[0]["e_rel_marginal"] if mid else None,
            "e_rel_0.9": hi[0]["e_rel_marginal"] if hi else None,
        }
        for r in d.get("ode_sde_sweep", []):
            if abs(r.get("eta", 0) - 0.5) < 1e-9:
                if r["T"] == 100:
                    rec["gap_T100"] = r["ode_sde_w2_endpoint"]
                if r["T"] == 200:
                    rec["gap_T200"] = r["ode_sde_w2_endpoint"]
        # tag convention diag_kl_b0p001 -> beta
        t = tag.replace("diag_kl_b", "").replace("p", ".")
        try:
            beta = float(t)
        except ValueError:
            beta = None
        rec["beta"] = beta
        rec["seed"] = 0
        dmap[tag] = rec
    ddf = pd.DataFrame(list(dmap.values()))
    if not ddf.empty:
        ddf = ddf.sort_values("beta")
        # attach diag rows to the matching seed-0 run summary
        df2 = df.merge(ddf.drop(columns=["seed"]), on="beta", how="left")
        df2.to_csv(out / "kl_summary.csv", index=False)
    else:
        df2 = df
        df2.to_csv(out / "kl_summary.csv", index=False)

    agg = df.groupby("beta").agg(
        reward_T40=("eval_reward_T40", "mean"),
        reward_T40_std=("eval_reward_T40", "std"),
        train_kl=("train_kl", "mean"),
        reward_T100=("final_reward_T100", "mean"),
        gap_T40=("eval_gap_T40", "mean"),
        radius=("eval_radius_T40", "mean"),
        n=("seed", "count"),
    )
    if not ddf.empty:
        agg = agg.join(ddf.set_index("beta")[["gap_T100", "gap_T200", "e_rel_0.5", "ref_w2_T100"]])
    print(agg.round(4).to_string())

    # plots
    def plot(xcol, ycol, yerr, path, ylabel, logx=True):
        sub = agg.reset_index()
        sub = sub[sub["beta"] > 0] if logx else sub
        if sub.empty or ycol not in sub.columns or sub[ycol].isna().all():
            print(f"[plot] skip {ycol}: no data")
            return
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        ax.errorbar(sub["beta"], sub[ycol], yerr=sub[yerr] if yerr in sub else None,
                    marker="o", capsize=3)
        if ycol == "reward_T40" and "train_kl" in sub.columns:
            ax2 = ax.twinx()
            ax2.plot(sub["beta"], sub["train_kl"], marker="s", color="gray", alpha=0.6,
                     label="achieved KL")
            ax2.set_ylabel("achieved KL (logged)")
            ax2.set_yscale("log")
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel("KL coefficient beta")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f"[plot] {path}")

    plot("beta", "reward_T40", "reward_T40_std", out / "beta_reward.png", "eval reward (T=40)")
    plot("beta", "gap_T100", None, out / "beta_gap.png", "ODE/SDE W2 @ T=100")
    plot("beta", "e_rel_0.5", None, out / "beta_erel.png", "e_rel @ t=0.5")
    plot("beta", "ref_w2_T100", None, out / "beta_refw2.png", "W2 to initial policy @ T=100")


if __name__ == "__main__":
    main()
