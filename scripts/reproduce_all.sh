#!/usr/bin/env bash
# One-click reproduction of the toy diffusion-RL training ground.
#
# Usage:
#   bash scripts/reproduce_all.sh [check|valid|pretrain|evalckpt|pilot|main|ring|kl|underfit|diag|diagmain|diagkl|verifypaper|finalpaper|all]
#
# finalpaper  = the minimal sequence serving Report.pdf, followed by
#               scripts/verify_paper_numbers.py
# verifypaper = only re-check the paper's numbers against outputs/
# all         = alias for finalpaper
#
# Env overrides:
#   PY   python interpreter   (default: anaconda env "final")
#   GPU  local GPU id         (default: 3)
#
# Batch launchers (pilot/main/ring/kl/underfit/diag*) use the GPU pool in experiments/*.yaml, not GPU.
set -euo pipefail

cd "$(dirname "$0")/.."
PY=${PY:-/mnt/vepfs/base2/zhuhongzhou/anaconda3/envs/final/bin/python}
GPU=${GPU:-3}
export PYTHONPATH="$PWD"
STAGE=${1:-all}

run_check() {
  echo "== environment check =="
  "$PY" -c "import torch, yaml, scipy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())"
  echo "project: $PWD"
}

run_valid() {
  echo "== validate tasks / analytic velocity / samplers =="
  CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/validate_flow.py
}

run_pretrain() {
  echo "== pretrain sphere (r=1, d=1024) =="
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u -m diffusion_rl.train_pretrain \
    --config configs/pretrain_sphere.yaml --tag pretrain_sphere_r1
  echo "== pretrain ring mixture (8 modes, d=1024) =="
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u -m diffusion_rl.train_pretrain \
    --config configs/pretrain_ring.yaml --tag pretrain_ring
}

run_evalckpt() {
  echo "== evaluate underfit checkpoints (sphere) =="
  CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/eval_checkpoints.py \
    --run outputs/pretrain_sphere_r1/seed0 \
    --steps 50 100 150 200 300 400 500 750 1000 1500 2000 3000 4000 \
    --T 40 100 --reward linear_unit
  echo "== evaluate underfit checkpoints (ring) =="
  CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/eval_checkpoints.py \
    --run outputs/pretrain_ring/seed0 \
    --steps 100 200 300 400 500 750 1000 2000 4000 \
    --T 40 100 --reward linear
}

run_pilot() {
  echo "== pilot: no radius penalty (documents null-space drift) =="
  "$PY" scripts/launch.py --spec experiments/pilot_sphere.yaml
}

run_diag() {
  echo "== diagnostics: pretrained sphere =="
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u -m diffusion_rl.run_diagnostics \
    --ckpt outputs/pretrain_sphere_r1/seed0/final.pt \
    --out_dir outputs/diagnostics --tag pretrain_sphere_final \
    --n_gap 384 --n_eval 1024 --n_probe 16384 --probe_steps 3000 --reward linear_unit
  echo "== diagnostics: pretrained sphere, matched n_gap=1024 (paper baseline) =="
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u -m diffusion_rl.run_diagnostics \
    --ckpt outputs/pretrain_sphere_r1/seed0/final.pt \
    --out_dir outputs/diagnostics --tag pretrain_sphere_final_n1024 \
    --n_gap 1024 --n_eval 1024 --n_probe 16384 --probe_steps 3000 --reward linear_unit
  echo "== diagnostics: pretrained ring =="
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u -m diffusion_rl.run_diagnostics \
    --ckpt outputs/pretrain_ring/seed0/final.pt \
    --out_dir outputs/diagnostics --tag pretrain_ring_final \
    --n_gap 384 --n_eval 1024 --n_probe 16384 --probe_steps 3000 --reward linear
  echo "== aggregate =="
  "$PY" -m diffusion_rl.collect_diagnostics --root outputs/diagnostics --out outputs/figures/diag_pretrain
}

run_main() {
  echo "== main sphere matrix (45 runs) =="
  "$PY" scripts/launch.py --spec experiments/main_sphere.yaml
  echo "== aggregate main results =="
  "$PY" -m diffusion_rl.plot_results --root outputs/rl_main --out outputs/figures/main_sphere
}

run_ring() {
  echo "== main ring matrix (30 runs) =="
  "$PY" scripts/launch.py --spec experiments/main_ring.yaml
  echo "== aggregate ring results =="
  "$PY" -m diffusion_rl.plot_results --root outputs/rl_ring --out outputs/figures/main_ring
}

run_kl() {
  echo "== Flow-GRPO KL sweep (24 runs) =="
  "$PY" scripts/launch.py --spec experiments/kl_sweep_sphere.yaml
  echo "== aggregate KL results =="
  "$PY" -m diffusion_rl.plot_results --root outputs/rl_kl --out outputs/figures/kl_sphere
}

run_diagmain() {
  echo "== diagnostics on main-matrix final checkpoints =="
  "$PY" scripts/launch.py --spec experiments/diag_main_sphere.yaml
  "$PY" -m diffusion_rl.collect_diagnostics --root outputs/diagnostics_main_sphere \
       --out outputs/figures/diag_main_sphere
}

run_diagkl() {
  echo "== diagnostics on KL-sweep final checkpoints =="
  "$PY" scripts/launch.py --spec experiments/diag_kl.yaml
  "$PY" -m diffusion_rl.collect_diagnostics --root outputs/diagnostics_kl --out outputs/figures/diag_kl
  echo "== KL trade-off analysis =="
  "$PY" -m diffusion_rl.analyze_kl --runs outputs/rl_kl --diag outputs/diagnostics_kl \
       --out outputs/figures/kl_sphere
}

run_underfit() {
  echo "== underfit-level ablation =="
  "$PY" scripts/launch.py --spec experiments/underfit_sphere.yaml
  "$PY" -m diffusion_rl.plot_results --root outputs/rl_underfit --out outputs/figures/underfit_sphere
}

run_verifypaper() {
  echo "== verify every number in Report.pdf against outputs/ =="
  "$PY" scripts/verify_paper_numbers.py
}

run_finalpaper() {
  echo "== final paper minimal sequence =="
  run_check
  run_valid
  run_pretrain
  run_evalckpt
  echo "== pilot: unpenalized pilot only (Fig 3 / Sec 4.1-4.2) =="
  "$PY" scripts/launch.py --spec experiments/pilot_sphere.yaml
  run_main
  run_ring
  run_kl
  run_underfit
  run_diag
  run_diagmain
  run_diagkl
  run_verifypaper
}

case "$STAGE" in
  check)      run_check ;;
  valid)      run_valid ;;
  pretrain)   run_pretrain ;;
  evalckpt)   run_evalckpt ;;
  pilot)      run_pilot ;;
  main)       run_main ;;
  ring)       run_ring ;;
  kl)         run_kl ;;
  diag)       run_diag ;;
  diagmain)   run_diagmain ;;
  diagkl)     run_diagkl ;;
  underfit)   run_underfit ;;
  verifypaper) run_verifypaper ;;
  finalpaper) run_finalpaper ;;
  all)        run_finalpaper ;;
  *)
    echo "unknown stage: $STAGE" >&2
    echo "usage: bash scripts/reproduce_all.sh [check|valid|pretrain|evalckpt|pilot|main|ring|kl|underfit|diag|diagmain|diagkl|verifypaper|finalpaper|all]" >&2
    exit 1
    ;;
esac

echo "== done: $STAGE =="
