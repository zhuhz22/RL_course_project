"""Validate tasks, analytic velocity, and ODE/SDE samplers.

Run from project root:
    PYTHONPATH=. python scripts/validate_flow.py
"""
import math
import sys

import torch

from diffusion_rl.flow import make_time_grid, sample_ode, sample_sde
from diffusion_rl.metrics import distribution_stats, mode_coverage_stats, paired_rms, sliced_wasserstein2
from diffusion_rl.tasks import RingMixture, SphereShell

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def check_gaussian():
    print("\n=== 1. Gaussian via analytic velocity (exact sanity check) ===")
    d = 1024
    sigma = 0.7
    task = RingMixture(dim=d, n_modes=1, ring_radius=0.0, blob_std=sigma, resid_std=sigma)
    g = torch.Generator(DEV).manual_seed(0)
    n = 2048

    def vfn(x, t):
        return task.analytic_velocity(x, t)

    x_ref = task.sample(n, generator=g, device=DEV)
    x1 = torch.randn(n, d, generator=g, device=DEV)
    ts = make_time_grid(40, DEV)

    x0_ode, _ = sample_ode(vfn, x1.clone(), ts)
    w2 = sliced_wasserstein2(x0_ode, x_ref, 64, generator=g)
    print(f"ODE vs target: W2={w2:.5f}  stats={distribution_stats(x0_ode)}")

    for eta in (0.5, 1.0):
        res = sample_sde(vfn, x1.clone(), ts, eta, generator=g, snapshot_indices=[20])
        w2s = sliced_wasserstein2(res["x0"], x_ref, 64, generator=g)
        x_mid = res["snaps"][20]
        eps = torch.randn(n, d, generator=g, device=DEV)
        x_ref_mid = 0.5 * x_ref + 0.5 * eps
        w2m = sliced_wasserstein2(x_mid, x_ref_mid, 64, generator=g)
        print(
            f"SDE eta={eta}: endpoint W2={w2s:.5f}  mid(t=.5) W2={w2m:.5f}  "
            f"paired_rms(ode,sde)={paired_rms(x0_ode, res['x0']):.4f}"
        )


def check_ring():
    print("\n=== 2. Ring mixture with analytic velocity ===")
    d = 1024
    task = RingMixture(dim=d, n_modes=8, ring_radius=2.0, blob_std=0.15, resid_std=0.05)
    g = torch.Generator(DEV).manual_seed(1)
    n = 2048
    x_ref = task.sample(n, generator=g, device=DEV)

    def vfn(x, t):
        return task.analytic_velocity(x, t)

    x1 = torch.randn(n, d, generator=g, device=DEV)
    ts = make_time_grid(40, DEV)
    x0_ode, _ = sample_ode(vfn, x1.clone(), ts)
    print("target coverage:", mode_coverage_stats(task, x_ref))
    print("ode    coverage:", mode_coverage_stats(task, x0_ode))
    print(f"ODE vs target W2={sliced_wasserstein2(x0_ode, x_ref, 64, generator=g):.5f}")
    print("ode stats:", distribution_stats(x0_ode))
    res = sample_sde(vfn, x1.clone(), ts, 0.5, generator=g)
    print("sde    coverage:", mode_coverage_stats(task, res["x0"]))
    print(f"SDE vs target W2={sliced_wasserstein2(res['x0'], x_ref, 64, generator=g):.5f}")
    print(f"ODE vs SDE paired rms={paired_rms(x0_ode, res['x0']):.4f}")


def check_sphere_sampling():
    print("\n=== 3. Sphere shell sampling stats ===")
    d = 1024
    task = SphereShell(dim=d, radius=1.0, sigma=0.05)
    g = torch.Generator(DEV).manual_seed(2)
    x = task.sample(4096, generator=g, device=DEV)
    print("stats:", distribution_stats(x))
    print("expected radius sqrt(r^2+d*sigma^2) =", math.sqrt(1.0 + d * 0.05**2))


if __name__ == "__main__":
    check_gaussian()
    check_ring()
    check_sphere_sampling()
