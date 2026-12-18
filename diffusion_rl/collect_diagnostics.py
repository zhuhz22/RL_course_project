"""Aggregate run_diagnostics outputs into tables and plots.

Usage:
    PYTHONPATH=. python -m diffusion_rl.collect_diagnostics --root outputs/diagnostics_main_sphere \
        --out outputs/figures/diag_main_sphere
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else Path("outputs/figures") / root.name
    out.mkdir(parents=True, exist_ok=True)

    rows, probe_rows = [], []
    for path in sorted(glob.glob(str(root / "*" / "diagnostics.json"))):
        d = json.load(open(path))
        tag = Path(path).parent.name
        row = {"tag": tag, "ckpt": d.get("ckpt", "")}
        for key in ("eval_T40", "eval_T100"):
            m = d.get(key, {})
            for k, v in m.items():
                if isinstance(v, (int, float)):
                    row[f"{key}/{k}"] = v
        for rec in d.get("ode_sde_sweep", []):
            if rec["T"] in (40, 100, 200):
                row[f"gap_T{rec['T']}_eta{rec['eta']}"] = rec["ode_sde_w2_endpoint"]
                row[f"w2tar_T{rec['T']}_eta{rec['eta']}"] = rec["ode_w2_target"]
        row["probe_train_loss"] = d.get("probe_train_loss", float("nan"))
        rows.append(row)
        for rec in d.get("probe_consistency", []):
            probe_rows.append({"tag": tag, **rec})

    df = pd.DataFrame(rows)
    df.to_csv(out / "diagnostics_summary.csv", index=False)
    pdd = pd.DataFrame(probe_rows)
    pdd.to_csv(out / "probe_consistency.csv", index=False)

    cols = [
        "tag",
        "eval_T100/ode_reward_mean",
        "eval_T100/ode_w2_target",
        "eval_T100/ode_radius_mean",
        "eval_T100/ode_mean_norm",
        "eval_T100/ref_w2",
        "gap_T100_eta0.5",
        "gap_T200_eta0.5",
        "probe_train_loss",
    ]
    show = df[[c for c in cols if c in df.columns]].copy()
    if not pdd.empty:
        mid = pdd[pdd["t"].between(0.45, 0.55)].groupby("tag")["e_rel_marginal"].mean()
        show["e_rel@t0.5"] = show["tag"].map(mid)
    print("\n== diagnostics summary ==")
    print(show.round(4).to_string(index=False))

    if not pdd.empty:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for tag, sub in pdd.groupby("tag"):
            sub = sub.sort_values("t")
            ax.plot(sub["t"], sub["e_rel_marginal"], marker="o", ms=3, label=tag)
        ax.set_xlabel("t")
        ax.set_ylabel("||v_probe - v_model|| / ||v_probe|| (marginal)")
        ax.set_title("forward-reverse consistency gap")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "e_rel_vs_t.png", dpi=160)
        plt.close(fig)
        print(f"[plot] {out/'e_rel_vs_t.png'}")

    if not df.empty and "gap_T100_eta0.5" in df:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(df["tag"], df["gap_T100_eta0.5"], label="T=100")
        if "gap_T200_eta0.5" in df:
            ax.bar(df["tag"], df["gap_T200_eta0.5"], alpha=0.5, label="T=200")
        ax.set_ylabel("ODE vs SDE endpoint W2")
        ax.set_title("sampling consistency gap")
        ax.tick_params(axis="x", rotation=60, labelsize=7)
        ax.grid(alpha=0.3, axis="y")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "gap_bar.png", dpi=160)
        plt.close(fig)
        print(f"[plot] {out/'gap_bar.png'}")


if __name__ == "__main__":
    main()
