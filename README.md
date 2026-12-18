# Reward Optimization and Diffusion Consistency in Diffusion Reinforcement Learning

Code, configurations, experiment manifests, and result records for the paper **[`Report.pdf`](Report.pdf)**.

Hongzhou Zhu (2026312302)

## Overview

We compare **Flow-GRPO**, **DiffusionNFT**, and **DiffusionART** on two synthetic distributions — a 1024-dimensional spherical shell and a ring of eight Gaussian components — and ask whether the updated model still predicts the score of its own noised samples. Alongside the reward, we measure radial drift, mode coverage, ODE/SDE path consistency, and a forward-velocity probe error.

This repository contains everything needed to reproduce every table, figure, and number in the paper:

- **`Report.pdf`** — the paper.
- **`diffusion_rl/`** — tasks, models, samplers, rewards, RL algorithms, baselines, diagnostics, and aggregation utilities.
- **`configs/`** and **`experiments/`** — pretraining/RL configs and per-experiment run manifests.
- **`scripts/`** — batch launcher, checkpoint evaluation, number verification, and one-click reproduction.
- **`outputs/`** — lightweight result records: `metrics.jsonl` and `config.yaml` per run, `diagnostics.json`, summary CSVs, and the paper number check.

Model checkpoints are hosted on [Hugging Face](https://huggingface.co/zhuhz22/RL_course_project).

## Repository Structure

```text
.
├── Report.pdf               # Final paper (Tables 1–3, Figs 1–8)
├── diffusion_rl/            # Core library: tasks, models, flow, rewards, algorithms, diagnostics
├── configs/                 # pretrain_sphere, pretrain_ring, rl_template
├── experiments/             # Experiment manifests (pilot, main, ring, KL, underfit, diagnostics)
├── scripts/                 # launch, eval_checkpoints, validate_flow, verify_paper_numbers, reproduce_all
├── outputs/                 # Result records and summary CSVs
└── requirements.txt
```

## Installation

Python 3.10 with PyTorch 2.5.0 (CUDA 12.1). Install the remaining dependencies and add the repo root to `PYTHONPATH`:

```bash
pip install -r requirements.txt
export PYTHONPATH=.
```

The experiments were run on 8×A800-80GB. Single-GPU stages use `GPU=3` by default (override with `GPU=<id>`); batch stages use the GPU pools defined in `experiments/*.yaml`. `scripts/reproduce_all.sh` defaults to `/mnt/vepfs/base2/zhuhongzhou/anaconda3/envs/final/bin/python`; set `PY=/path/to/python` to use another interpreter.

## Reproduction

### One-click reproduction of the paper

```bash
bash scripts/reproduce_all.sh finalpaper
```

This runs the minimal sequence of stages behind the paper, then verifies every number against the recorded outputs:

| Stage | Description | Key outputs |
|---|---|---|
| `check` | Environment check | — |
| `valid` | Analytic task distributions, velocity fields, and samplers | — |
| `pretrain` | Pretrain sphere and ring models | `outputs/pretrain_sphere_r1/`, `outputs/pretrain_ring/` |
| `evalckpt` | Evaluate pretraining checkpoints (T=40/100) | step 400/500 radii (§3) |
| `pilot` | Unpenalized pilot, 3 methods × 2 seeds | `outputs/rl/pilot_*/` (Fig 3, §4.1–4.2) |
| `main` | Main sphere matrix (45 runs) + aggregation | `outputs/figures/main_sphere/final_summary.csv` (Tables 1–2, Fig 5 left) |
| `ring` | Ring matrix (30 runs) + aggregation | `outputs/figures/main_ring/final_summary.csv` (Fig 5 right, §4.4–4.6) |
| `kl` | Flow-GRPO KL sweep (8 β × 3 seeds) + aggregation | `outputs/rl_kl/`, `outputs/figures/kl_sphere/kl_summary.csv` (Figs 7–8, §6) |
| `underfit` | Underfit-start ablation + aggregation | `outputs/figures/underfit_sphere/final_summary.csv` (§4.6) |
| `diag` | Pretrained-model diagnostics (sphere, ring) + aggregation | `outputs/diagnostics/` (Table 3, Fig 6, §5.2) |
| `diagmain` | Diagnostics on main-matrix checkpoints | `outputs/diagnostics_main_sphere/` (Table 3, Fig 6, §5.4) |
| `diagkl` | Diagnostics on KL-sweep checkpoints + KL analysis | `outputs/diagnostics_kl/`, `kl_summary.csv` (Fig 7, §6.1) |
| `verifypaper` | Verify all paper numbers | `outputs/paper_numbers_check.csv` |

Individual stages can also be run:

```bash
bash scripts/reproduce_all.sh main       # also: pretrain, evalckpt, pilot, ring, kl, underfit, diag, diagmain, diagkl, verifypaper
bash scripts/reproduce_all.sh all        # alias for finalpaper
```

> **Note:** `outputs/` already contains result records. When retraining into a non-empty run directory, `make_run_dir` appends an `_r1` suffix. For a strictly clean run, move the existing `outputs/` records aside or work in a fresh copy.

### Verify the paper's numbers

```bash
PYTHONPATH=. python scripts/verify_paper_numbers.py
```

The script reads the CSVs, JSON diagnostics, and `metrics.jsonl` files under `outputs/`, and re-samples a few checkpoints to verify the numbers derived from Fig 2 right, Fig 3, and §3/§4.5.

| Checkpoints available | Result |
|---|---|
| Yes | 108 PASS / 2 ROUNDING / 0 FAIL |
| No (only this repo's records) | 99 PASS / 2 ROUNDING / 1 SKIP |

The two ROUNDING entries refer to last-digit rounding in the paper text (Table 1 ReFL radius printed as 1.50 vs. exact 1.494963; §4.5 mean entropy range printed as 0.06–0.19 vs. exact 0.069–0.195). Pass `--no-checkpoints` to skip the sampling checks explicitly.

## Model Checkpoints

All model weights are on Hugging Face: **[zhuhz22/RL_course_project](https://huggingface.co/zhuhz22/RL_course_project)** (160 files, 2.32 GB; weights only, optimizers stripped).

```bash
huggingface-cli download zhuhz22/RL_course_project --local-dir hf_checkpoints
cp -r hf_checkpoints/checkpoints/* outputs/    # drop the leading checkpoints/ prefix
```

Paths map 1:1 onto `outputs/`, e.g. `checkpoints/rl_main/main_linunit_grpo/seed0/final.pt` → `outputs/rl_main/main_linunit_grpo/seed0/final.pt`. The checkpoints are required for the 9 sampling-based verification checks, `run_diagnostics`, and any figure values that require re-sampling a model (Fig 2 right, Fig 3, §3 step radii, §4.5 mode fraction).

## Paper Artifacts

| Paper item | Stage | Source in this repo |
|---|---|---|
| Table 1 (linear shell) | `main` | `outputs/figures/main_sphere/final_summary.csv`, `source=="eval_T40"`, `tag=="main_linunit_*"` |
| Table 2 (quadratic / cap) | `main` | same file, `tag=="main_quadunit_*"` or `main_cap_*` |
| Table 3, Fig 6, §5.4 | `diag`, `diagmain`, `diagkl` | `outputs/diagnostics/pretrain_sphere_final_n1024/diagnostics.json`, `outputs/diagnostics_main_sphere/diag_*_s0/diagnostics.json`, `outputs/diagnostics_kl/diag_kl_b*/diagnostics.json` |
| Fig 1, Fig 4 | analytic | `diffusion_rl/tasks/ring.py`, `diffusion_rl/flow.py:forward_noise`, `diffusion_rl/rewards.py:NormPenaltyReward` |
| Fig 2 left/middle | analytic | `diffusion_rl/tasks/sphere.py`, `diffusion_rl/tasks/ring.py` |
| Fig 2 right, §3 | `pretrain`, `evalckpt` | `outputs/pretrain_sphere_r1/seed0/` (T=100 ODE radius from checkpoints) |
| Fig 3, §4.1–4.2 | `pilot` | `outputs/rl/pilot_*_linunit_mild/seed*/metrics.jsonl`; Fig 3 (z, r) from 100-step sampling of `final.pt` |
| Fig 5, §4.3–4.4 | `main`, `ring` | `outputs/figures/main_sphere/final_summary.csv`, `outputs/figures/main_ring/final_summary.csv` |
| Fig 7, Fig 8, §6 | `kl`, `diagkl` | `outputs/figures/kl_sphere/kl_summary.csv` (rewards: 3-seed mean±SD; `e_rel_0.5`: seed 0 diagnostic) |
| §4.6 underfit | `underfit` | `outputs/figures/underfit_sphere/final_summary.csv`, `source=="final_T100"` |
| §5.2 ring probe validation | `diag` | `outputs/diagnostics/pretrain_ring_final/diagnostics.json` |
| All numbers | `verifypaper` | `outputs/paper_numbers_check.csv` |
