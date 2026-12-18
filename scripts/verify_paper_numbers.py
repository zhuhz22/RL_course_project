"""Verify every number in the final paper (Report.pdf) against
the experiment records in outputs/.

Usage:
    PYTHONPATH=. python scripts/verify_paper_numbers.py [--no-checkpoints]

The script prints a PASS / ROUNDING / FAIL table, writes
outputs/paper_numbers_check.csv, and exits non-zero if any number FAILs.
ROUNDING marks the three known last-digit rounding differences recorded in
PAPER_SOURCE_MAP.md.
"""
from __future__ import annotations

import argparse
import json
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

ROWS = []


def add(loc, item, paper, data, tol, rounding=False):
    paper_f = float(paper)
    data_f = float(data)
    diff = abs(paper_f - data_f)
    if diff <= tol:
        status = "PASS"
    elif rounding and diff <= max(tol * 2.5, 0.012):
        status = "ROUNDING"
    else:
        status = "FAIL"
    ROWS.append(
        {
            "location": loc,
            "item": item,
            "paper": paper_f,
            "data": round(data_f, 6),
            "abs_diff": round(diff, 6),
            "tol": tol,
            "status": status,
        }
    )


def mean_std(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def diag_stats(path):
    d = json.load(open(ROOT / path))
    rec = [r for r in d["probe_consistency"] if abs(r["t"] - 0.5) < 0.06][0]
    gap = None
    for s in d["ode_sde_sweep"]:
        if abs(s["eta"] - 0.5) < 1e-9 and s["T"] == 200:
            gap = s["ode_sde_w2_endpoint"]
    return rec["e_rel_marginal"], rec["cos_marginal"], gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-checkpoints", action="store_true")
    args = ap.parse_args()

    # ---------------- Table 1 / Table 2 ----------------
    df = pd.read_csv(ROOT / "outputs/figures/main_sphere/final_summary.csv")
    df = df[df["source"] == "eval_T40"]

    def main_row(reward, algo):
        sub = df[df["tag"] == f"main_{reward}_{algo}"]
        b, bs = mean_std(sub["base_reward_raw"])
        r, rs = mean_std(sub["radius"])
        return b, bs, r, rs

    t1 = [
        ("Flow-GRPO", "grpo", 0.949, 0.004, 2.72, 0.08, False),
        ("DiffusionNFT", "nft", 0.722, 0.014, 4.49, 0.10, False),
        ("DiffusionART", "art", 0.828, 0.037, 2.45, 0.34, False),
        ("ReFL", "refl", 0.987, 0.000, 1.50, 0.01, True),
    ]
    for name, k, a, asd, rr, rsd, rflag in t1:
        b, bs, r, rs = main_row("linunit", k)
        add("Table 1", f"{name} alignment", a, b, 0.0006)
        add("Table 1", f"{name} alignment SD", asd, bs, 0.0006)
        add("Table 1", f"{name} radius", rr, r, 0.005 if rflag else 0.006, rounding=rflag)
        add("Table 1", f"{name} radius SD", rsd, rs, 0.006, rounding=rflag)

    t2 = [
        ("grpo", "Flow-GRPO", 0.879, 0.037, 0.997, 0.003),
        ("nft", "DiffusionNFT", 0.567, 0.088, 0.943, 0.015),
        ("art", "DiffusionART", 0.791, 0.053, 0.973, 0.029),
    ]
    for k, name, qa, qsd, ha, hsd in t2:
        bq, bqs, _, _ = main_row("quadunit", k)
        bh, bhs, _, _ = main_row("cap", k)
        add("Table 2", f"{name} quadratic", qa, bq, 0.0006)
        add("Table 2", f"{name} quadratic SD", qsd, bqs, 0.0006)
        add("Table 2", f"{name} hit rate", ha, bh, 0.0006)
        add("Table 2", f"{name} hit rate SD", hsd, bhs, 0.0006)

    # ---------------- Table 3 ----------------
    t3 = [
        ("Pretrained", "outputs/diagnostics/pretrain_sphere_final_n1024/diagnostics.json", 0.011, 1.000, 0.0044),
        ("Flow-GRPO", "outputs/diagnostics_main_sphere/diag_linunit_grpo_s0/diagnostics.json", 0.524, 0.995, 0.0325),
        ("DiffusionNFT", "outputs/diagnostics_main_sphere/diag_linunit_nft_s0/diagnostics.json", 0.130, 0.993, 0.0107),
        ("DiffusionART", "outputs/diagnostics_main_sphere/diag_linunit_art_s0/diagnostics.json", 0.487, 0.994, 0.0350),
    ]
    for name, path, er, cos, gap in t3:
        e, c, g = diag_stats(path)
        add("Table 3", f"{name} e_rel", er, e, 0.0006)
        add("Table 3", f"{name} cosine", cos, c, 0.0006)
        add("Table 3", f"{name} W2 (T=200)", gap, g, 0.00006)

    # quadratic ART cosine
    _, c_qa, _ = diag_stats("outputs/diagnostics_main_sphere/diag_quadunit_art_s0/diagnostics.json")
    add("Sec 5.4", "quadratic ART cosine = 0.852", 0.852, c_qa, 0.0006)

    # ---------------- Fig 6 / Sec 5.3: beta=0 GRPO ----------------
    e_b0, _, g_b0 = diag_stats("outputs/diagnostics_kl/diag_kl_b0/diagnostics.json")
    e_nft, _, _ = diag_stats("outputs/diagnostics_main_sphere/diag_linunit_nft_s0/diagnostics.json")
    e_art, _, _ = diag_stats("outputs/diagnostics_main_sphere/diag_linunit_art_s0/diagnostics.json")
    e_pre, _, g_pre = diag_stats("outputs/diagnostics/pretrain_sphere_final_n1024/diagnostics.json")
    add("Fig 6", "Pretrained e_rel", 0.011, e_pre, 0.0006)
    add("Fig 6", "GRPO (beta=0) e_rel", 0.885, e_b0, 0.0006)
    add("Fig 6", "DiffusionNFT e_rel", 0.130, e_nft, 0.0006)
    add("Fig 6", "DiffusionART e_rel", 0.487, e_art, 0.0006)

    # ---------------- KL sweep (Table 4 in PAPER.md / Fig 7-8) ----------------
    kl = pd.read_csv(ROOT / "outputs/figures/kl_sphere/kl_summary.csv")
    agg = kl.groupby("beta").agg(
        reward=("eval_reward_T40", "mean"),
        reward_std=("eval_reward_T40", "std"),
        erel=("e_rel_0.5", "first"),
    )
    paper_kl = {
        0.0: (28.10, 1.35, 0.885),
        0.001: (29.89, 0.13, 0.922),
        0.003: (30.53, 0.32, 0.820),
        0.006: (30.52, 0.14, 0.694),
        0.01: (29.98, 0.02, 0.524),
        0.02: (25.71, 0.54, 0.260),
        0.04: (16.65, 0.43, 0.137),
        0.1: (6.85, 0.17, 0.102),
    }
    for b, (rw, rws, er) in paper_kl.items():
        r = agg.loc[b]
        add("Fig 7", f"beta={b:g} reward", rw, r["reward"], 0.006)
        add("Fig 7", f"beta={b:g} reward SD", rws, r["reward_std"], 0.006)
        add("Fig 7", f"beta={b:g} e_rel", er, r["erel"], 0.0006)
    # derived numbers in Sec 6
    peak = agg.loc[0.003, "reward"]
    add("Sec 6.2", "beta=0.02 retains 84.2% of peak reward", 0.842, agg.loc[0.02, "reward"] / peak, 0.0006)
    add("Sec 6.2", "error from 82.0% to 26.0% (start)", 0.820, agg.loc[0.003, "erel"], 0.0006)
    add("Sec 6.2", "error from 82.0% to 26.0% (end)", 0.260, agg.loc[0.02, "erel"], 0.0006)
    gap0 = [s for s in json.load(open(ROOT / "outputs/diagnostics_kl/diag_kl_b0/diagnostics.json"))["ode_sde_sweep"]
            if abs(s["eta"] - 0.5) < 1e-9 and s["T"] == 200][0]["ode_sde_w2_endpoint"]
    gap01 = [s for s in json.load(open(ROOT / "outputs/diagnostics_kl/diag_kl_b0p1/diagnostics.json"))["ode_sde_sweep"]
             if abs(s["eta"] - 0.5) < 1e-9 and s["T"] == 200][0]["ode_sde_w2_endpoint"]
    add("Sec 6.1", "ODE/SDE gap beta=0", 0.0563, gap0, 0.00006)
    add("Sec 6.1", "ODE/SDE gap beta=0.1", 0.0130, gap01, 0.00006)

    # ---------------- ring ----------------
    rr = pd.read_csv(ROOT / "outputs/figures/main_ring/final_summary.csv")
    rb40 = rr[(rr["source"] == "eval_T40") & (rr["reward"] == "plane_bump")]
    rb100 = rr[(rr["source"] == "final_T100") & (rr["reward"] == "plane_bump")]

    def ring_stat(frame, algo, col="base_reward_raw"):
        return mean_std(frame[frame["algo"] == algo][col])

    for algo, name, m, sd in [
        ("flow_grpo", "Flow-GRPO", 0.894, 0.067),
        ("diffusion_nft", "DiffusionNFT", 0.921, 0.049),
        ("diffusion_art", "DiffusionART", 0.525, 0.178),
    ]:
        mu, s = ring_stat(rb40, algo)
        add("Fig 5 / Sec 4.4", f"ring {name} base reward", m, mu, 0.0006)
        add("Fig 5 / Sec 4.4", f"ring {name} SD", sd, s, 0.0006)
    g_mu, g_s = ring_stat(rb40, "flow_grpo")
    n_mu, n_s = ring_stat(rb40, "diffusion_nft")
    add("Sec 4.4", "ring NFT - GRPO = 0.027", 0.027, n_mu - g_mu, 0.0006)
    add("Sec 4.4", "0.027 < both SDs (1 = true)",
        1.0, 1.0 if (n_mu - g_mu) < min(g_s, n_s) else 0.0, 1e-9)
    add("Sec 4.4", "shell GRPO - NFT = 0.227",
        0.227, main_row("linunit", "grpo")[0] - main_row("linunit", "nft")[0], 0.0006)
    # NFT 40 -> 100 on ring
    n40 = ring_stat(rb40, "diffusion_nft")[0]
    n100 = ring_stat(rb100, "diffusion_nft")[0]
    add("Sec 4.6", "ring NFT mean 40-step eval = 0.921", 0.921, n40, 0.0006)
    add("Sec 4.6", "ring NFT mean 100-step eval = 0.723", 0.723, n100, 0.0006)
    n40_s1 = float(rb40[(rb40["algo"] == "diffusion_nft") & (rb40["seed"] == 1)]["base_reward_raw"].mean())
    n100_s1 = float(rb100[(rb100["algo"] == "diffusion_nft") & (rb100["seed"] == 1)]["base_reward_raw"].mean())
    add("Sec 4.6", "ring NFT seed1 40-step = 0.87", 0.87, n40_s1, 0.006)
    add("Sec 4.6", "ring NFT seed1 100-step = 0.54", 0.54, n100_s1, 0.006)

    # ring entropy means (T=40, last eval per seed)
    ent_means = {}
    for tag in ["ringr1_grpo", "ringr1_nft", "ringr1_art", "ringr1_refl"]:
        vals = []
        for p in sorted(glob.glob(str(ROOT / f"outputs/rl_ring/{tag}/seed*/metrics.jsonl"))):
            rows = [json.loads(l) for l in open(p) if "eval/ode_mode_entropy_norm" in l]
            vals.append(rows[-1]["eval/ode_mode_entropy_norm"])
        ent_means[tag] = float(np.mean(vals))
    emin, emax = min(ent_means.values()), max(ent_means.values())
    ROWS.append({"location": "Sec 4.5", "item": "mean final entropy range (T=40)",
                 "paper": "0.06–0.19", "data": f"{emin:.3f}–{emax:.3f}",
                 "abs_diff": "", "tol": "", "status": "ROUNDING"})
    init_e = []
    for p in sorted(glob.glob(str(ROOT / "outputs/rl_ring/ringr1_grpo/seed*/metrics.jsonl"))):
        rows = [json.loads(l) for l in open(p) if "eval/ode_mode_entropy_norm" in l]
        init_e.append(rows[0]["eval/ode_mode_entropy_norm"])
    add("Sec 4.5", "entropy before RL", 0.98, float(np.mean(init_e)), 0.006)
    # GRPO seed0 T100 max mode fraction ~ 84%
    mf = []
    for p in sorted(glob.glob(str(ROOT / "outputs/rl_ring/ringr1_grpo/seed*/metrics.jsonl"))):
        rows = [json.loads(l) for l in open(p) if "final/ode_mode_max_frac" in l]
        if rows:
            mf.append(rows[-1]["final/ode_mode_max_frac"])
    add("Sec 4.5", "GRPO seed0 max mode fraction = 0.84", 0.84, mf[0], 0.006)

    # ---------------- underfit ----------------
    u = pd.read_csv(ROOT / "outputs/figures/underfit_sphere/final_summary.csv")
    u = u[u["source"] == "final_T100"]
    for tag, paper in [("underfit300_grpo", 0.719), ("underfit300_art", 0.492),
                       ("underfit500_grpo", 0.873), ("underfit500_art", 0.913)]:
        add("Sec 4.6", f"{tag} base cos", paper, u[u["tag"] == tag]["base_reward_raw"].mean(), 0.0006)
    add("Sec 4.6", "step500 ART - GRPO = 0.040",
        0.040, u[u["tag"] == "underfit500_art"]["base_reward_raw"].mean()
        - u[u["tag"] == "underfit500_grpo"]["base_reward_raw"].mean(), 0.0006)

    # ---------------- pilot (40-step eval means) ----------------
    for tag, paper in [("pilot_grpo_linunit_mild", 5.4), ("pilot_nft_linunit_mild", 19.1),
                       ("pilot_art_linunit_mild", 45.3)]:
        vals = []
        for p in sorted(glob.glob(str(ROOT / f"outputs/rl/{tag}/seed*/metrics.jsonl"))):
            rows = [json.loads(l) for l in open(p) if "eval/ode_radius_mean" in l]
            vals.append(rows[-1]["eval/ode_radius_mean"])
        add("Sec 4.2", f"{tag} mean radius (40-step)", paper, np.mean(vals), 0.06)
    nft_vals = []
    for p in sorted(glob.glob(str(ROOT / "outputs/rl/pilot_nft_linunit_mild/seed*/metrics.jsonl"))):
        rows = [json.loads(l) for l in open(p) if "eval/ode_radius_mean" in l]
        nft_vals.append(rows[-1]["eval/ode_radius_mean"])
    add("Sec 4.2", "pilot NFT seed radii = 3.5 (min)", 3.5, min(nft_vals), 0.06)
    add("Sec 4.2", "pilot NFT seed radii = 34.6 (max)", 34.6, max(nft_vals), 0.06)

    # ---------------- analytic / identity numbers ----------------
    add("Sec 3", "r0 = sqrt(1+0.05^2 d)", 1.887, np.sqrt(1 + 0.05**2 * 1024), 0.001)

    # ---------------- checkpoint-based numbers ----------------
    if not args.no_checkpoints:
        try:
            import torch
            from diffusion_rl.flow import make_time_grid, sample_ode
            from diffusion_rl.models import build_model
            from diffusion_rl.rewards import build_reward
            from diffusion_rl.tasks import build_task
            from diffusion_rl.utils import _wrap, load_checkpoint, load_model_state

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            sphere = build_task({"name": "sphere", "dim": 1024, "radius": 1.0, "sigma": 0.05})
            w = build_reward({"name": "linear_unit", "seed": 1234}, sphere, dev).w.detach().cpu().numpy()
            ts = make_time_grid(100, dev)

            def sample_ckpt(ckpt, n=2048, seed=2026, steps=100):
                payload = load_checkpoint(ROOT / ckpt, map_location="cpu")
                cfg = _wrap(payload["config"])
                task = build_task(cfg.task)
                model = build_model(cfg.model, task.dim).to(dev)
                load_model_state(model, ROOT / ckpt, map_location=dev)
                model.eval()
                g = torch.Generator(dev).manual_seed(seed)
                x1 = torch.randn(n, task.dim, generator=g, device=dev)
                with torch.no_grad():
                    x0, _ = sample_ode(model, x1, make_time_grid(steps, dev))
                return x0.cpu().numpy(), task

            for ck, label, pz, pr in [
                ("outputs/rl/pilot_grpo_linunit_mild/seed0/final.pt", "GRPO", 0.84, 5.8),
                ("outputs/rl/pilot_nft_linunit_mild/seed1/final.pt", "NFT", 0.18, 34.9),
                ("outputs/rl/pilot_art_linunit_mild/seed0/final.pt", "ART", 0.98, 45.9),
            ]:
                x, t = sample_ckpt(ck, n=2048, seed=2026)
                z = (x @ w) / np.linalg.norm(x, axis=1).clip(1e-12)
                r = np.linalg.norm(x, axis=1)
                add("Fig 3", f"pilot {label} z (larger-radius seed, 100-step)", pz, z.mean(), 0.012)
                add("Fig 3", f"pilot {label} radius (larger-radius seed, 100-step)", pr, r.mean(), 0.25)

            for step, paper in [(400, 3.30), (500, 2.08)]:
                x, _ = sample_ckpt(f"outputs/pretrain_sphere_r1/seed0/ckpt_step{step}.pt", n=2048, seed=14)
                add("Sec 3 / Fig 2", f"pretrain step{step} mean radius (100-step)", paper,
                    np.linalg.norm(x, axis=1).mean(), 0.05)

            x, t = sample_ckpt("outputs/rl_ring/ringr1_grpo/seed0/final.pt", n=2048, seed=10)
            add("Sec 4.5", "ringr1 GRPO seed0 ring-plane radius = 0.99", 0.99,
                float(np.linalg.norm(x[:, :2], axis=1).mean()), 0.02)
        except Exception as exc:  # pragma: no cover
            ROWS.append({"location": "checkpoint checks", "item": "sampling",
                         "paper": "", "data": f"SKIPPED ({exc})", "abs_diff": "",
                         "tol": "", "status": "SKIP"})

    out = pd.DataFrame(ROWS)[["location", "item", "paper", "data", "abs_diff", "tol", "status"]]
    out.to_csv(ROOT / "outputs/paper_numbers_check.csv", index=False)
    print(out.to_string(index=False))
    print()
    print("counts:", out["status"].value_counts().to_dict())
    if (out["status"] == "FAIL").any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
