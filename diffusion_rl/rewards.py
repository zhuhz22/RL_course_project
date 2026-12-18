"""Reward library for the toy training ground.

Rewards are built from config and optionally rescaled so that their spread
under the reference data distribution is O(1) (important: the reward scale
interacts with KL strength and with NFT's group normalization).

Design axes used in the experiments:
  * smooth dense      : linear / quadratic / cosine-exp / gaussian-bump
  * sparse smooth     : sharply peaked cosine-exp
  * rule / binary     : cap indicator, group top-k
  * shape vs mean     : linear (shifts mean) vs quadratic (changes shape,
                        mean-neutral on a symmetric base distribution)
  * differentiable    : several rewards also expose gradients, used by the
                        ReFL-style direct-reward-gradient baseline
"""
from __future__ import annotations

import math
from typing import Optional

import torch


def _as_1d(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1)


class Reward:
    """Base reward. Subclasses implement `raw`; callers use the scaled value."""

    differentiable: bool = True
    group_dependent: bool = False

    def __init__(self, name: str, scale: float = 1.0, normalize: bool = True):
        self.name = name
        self.scale = float(scale)
        self.normalize = bool(normalize)
        self.ref_mean: float = 0.0
        self.ref_std: float = 1.0

    def raw(self, x: torch.Tensor, group_shape: Optional[tuple[int, int]] = None) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, x: torch.Tensor, group_shape: Optional[tuple[int, int]] = None) -> torch.Tensor:
        return self.scale * self.raw(x, group_shape=group_shape)

    def describe(self) -> dict:
        return {
            "reward": self.name,
            "reward_scale": self.scale,
            "reward_ref_mean": self.ref_mean,
            "reward_ref_std": self.ref_std,
            "reward_differentiable": self.differentiable,
            "reward_group_dependent": self.group_dependent,
        }

    def calibrate(self, x_ref: torch.Tensor, group_size: int = 16) -> None:
        """Set scale so that the reference reward std is ~1 (unless disabled)."""
        with torch.no_grad():
            gs = None
            if self.group_dependent:
                n = (x_ref.shape[0] // group_size) * group_size
                gs = (n // group_size, group_size)
                x_ref = x_ref[:n]
            r = self.raw(x_ref, group_shape=gs)
            self.ref_mean = float(r.mean())
            self.ref_std = float(r.std())
            if self.normalize and self.ref_std > 1e-8:
                # binary rewards are left on their natural scale
                self.scale = 1.0 / self.ref_std


# ---------------------------------------------------------------------------
# Direction-based rewards
# ---------------------------------------------------------------------------


class LinearReward(Reward):
    """r = <x, w>  (differentiable, mean-shifting)."""

    def __init__(self, w: torch.Tensor, normalize: bool = True):
        super().__init__("linear", normalize=normalize)
        self.w = w

    def raw(self, x, group_shape=None):
        return x @ self.w


class QuadraticReward(Reward):
    """r = <x, w>^2  (differentiable; symmetric, changes shape not mean)."""

    def __init__(self, w: torch.Tensor, normalize: bool = True):
        super().__init__("quadratic", normalize=normalize)
        self.w = w

    def raw(self, x, group_shape=None):
        z = x @ self.w
        return z * z


class UnitLinearReward(Reward):
    """r = <x, w> / ||x||  (direction-only mean shift, immune to radius drift)."""

    def __init__(self, w: torch.Tensor, normalize: bool = True):
        super().__init__("linear_unit", normalize=normalize)
        self.w = w

    def raw(self, x, group_shape=None):
        return (x @ self.w) / x.norm(dim=-1).clamp_min(1e-12)


class UnitQuadraticReward(Reward):
    """r = (<x, w> / ||x||)^2  (direction-only shape change, mean-neutral)."""

    def __init__(self, w: torch.Tensor, normalize: bool = True):
        super().__init__("quadratic_unit", normalize=normalize)
        self.w = w

    def raw(self, x, group_shape=None):
        z = (x @ self.w) / x.norm(dim=-1).clamp_min(1e-12)
        return z * z


class CosineExpReward(Reward):
    """r = exp(kappa * cos(x, w))  (differentiable, bounded, smooth)."""

    def __init__(self, w: torch.Tensor, kappa: float = 20.0, normalize: bool = True):
        super().__init__("cosine_exp", normalize=normalize)
        self.w = w
        self.kappa = float(kappa)

    def raw(self, x, group_shape=None):
        z = (x @ self.w) / x.norm(dim=-1).clamp_min(1e-12)
        return torch.exp(self.kappa * z)


class DistanceReward(Reward):
    """r = -||x-c||^2 (squared=True) or exp(-||x-c||^2/(2 sigma^2))."""

    def __init__(self, center: torch.Tensor, sigma: Optional[float] = None, normalize: bool = True):
        super().__init__("distance" if sigma is None else "gaussian_bump", normalize=normalize)
        self.center = center
        self.sigma = sigma

    def raw(self, x, group_shape=None):
        d2 = ((x - self.center) ** 2).sum(dim=-1)
        if self.sigma is None:
            return -d2
        return torch.exp(-d2 / (2.0 * self.sigma ** 2))


class RingRadiusReward(Reward):
    """r = -(|x_{1:2}| - r_target)^2  (shape-changing, mean-neutral)."""

    def __init__(self, r_target: float, normalize: bool = True):
        super().__init__("ring_radius", normalize=normalize)
        self.r_target = float(r_target)

    def raw(self, x, group_shape=None):
        r = x[:, :2].norm(dim=-1)
        return -(r - self.r_target) ** 2


class PlaneDistanceReward(Reward):
    """Mode-target reward on the first two coordinates (ring plane).

    raw = -||x_2 - c||^2 (sigma=None) or exp(-||x_2-c||^2/(2 sigma^2)).
    Ignores residual dimensions, which are handled by a residual penalty.
    """

    def __init__(self, center2: torch.Tensor, sigma: Optional[float] = None, normalize: bool = True):
        super().__init__("plane_bump" if sigma is not None else "plane_distance", normalize=normalize)
        self.center2 = center2
        self.sigma = sigma

    def raw(self, x, group_shape=None):
        d2 = ((x[:, :2] - self.center2) ** 2).sum(dim=-1)
        if self.sigma is None:
            return -d2
        return torch.exp(-d2 / (2.0 * self.sigma ** 2))


# ---------------------------------------------------------------------------
# Rule / binary rewards
# ---------------------------------------------------------------------------


class CapIndicatorReward(Reward):
    """r = 1[ cos(x,w) > tau ]  (non-differentiable, sparse, binary)."""

    differentiable = False

    def __init__(self, w: torch.Tensor, tau: Optional[float] = None, hit_frac: float = 0.1):
        super().__init__("cap_indicator", normalize=False)
        self.w = w
        self.tau = tau
        self.hit_frac = float(hit_frac)

    def calibrate(self, x_ref, group_size: int = 16):
        with torch.no_grad():
            if self.tau is None:
                z = (x_ref @ self.w) / x_ref.norm(dim=-1).clamp_min(1e-12)
                self.tau = float(torch.quantile(z, 1.0 - self.hit_frac))
            self.ref_mean = float(self.raw(x_ref).mean())
            self.ref_std = float(self.raw(x_ref).std())

    def raw(self, x, group_shape=None):
        z = (x @ self.w) / x.norm(dim=-1).clamp_min(1e-12)
        return (z > float(self.tau)).to(x.dtype)


class GroupTopKReward(Reward):
    """1 for the top `frac` fraction of scores within each group (sparse)."""

    differentiable = False
    group_dependent = True

    def __init__(self, score: Reward, frac: float = 0.25):
        super().__init__("group_topk", normalize=False)
        self.score = score
        self.frac = float(frac)

    def raw(self, x, group_shape=None):
        assert group_shape is not None, "GroupTopKReward needs group_shape=(B,G)"
        b, g = group_shape
        s = self.score.raw(x).reshape(b, g)
        k = max(1, int(round(self.frac * g)))
        idx = torch.topk(s, k, dim=1).indices
        out = torch.zeros_like(s)
        out.scatter_(1, idx, 1.0)
        return out.reshape(-1)


class QuantizedReward(Reward):
    """Monotone quantization of a base reward into `levels` bins."""

    differentiable = False

    def __init__(self, base: Reward, levels: int = 4):
        super().__init__("quantized_" + base.name, normalize=False)
        self.base = base
        self.levels = int(levels)
        self.thresholds: Optional[torch.Tensor] = None

    def calibrate(self, x_ref, group_size: int = 16):
        with torch.no_grad():
            r = self.base.raw(x_ref)
            qs = torch.linspace(0.0, 1.0, steps=self.levels + 1)[1:-1]
            self.thresholds = torch.quantile(r, qs.to(r.device))
            self.ref_mean = float(self.raw(x_ref).mean())
            self.ref_std = float(self.raw(x_ref).std())

    def raw(self, x, group_shape=None):
        assert self.thresholds is not None
        r = self.base.raw(x)
        lvl = torch.bucketize(r, self.thresholds).to(r.dtype)
        return lvl / float(self.levels - 1)


# ---------------------------------------------------------------------------
# Optional radial (null-space) penalty
# ---------------------------------------------------------------------------


class NormPenaltyReward(Reward):
    """base(x) - lam * (||x[start_dim:]||/r0 - 1)^2.

    Reward functions that depend only on direction are invariant to the
    sample radius, leaving a huge null space in high dimension. This
    wrapper gives the task a well-posed radial scale while preserving the
    directional preference. `start_dim=2` penalizes only the residual
    (off-plane) norm, which is the right control for the ring tasks.
    """

    def __init__(self, base: Reward, lam: float, r0: float, start_dim: int = 0):
        super().__init__(base.name + "_pen", normalize=base.normalize)
        self.base = base
        self.lam = float(lam)
        self.r0 = float(r0)
        self.start_dim = int(start_dim)
        self.differentiable = base.differentiable
        self.group_dependent = base.group_dependent

    def raw(self, x, group_shape=None):
        z = x[:, self.start_dim :]
        pen = (z.norm(dim=-1) / self.r0 - 1.0) ** 2
        return self.base.raw(x, group_shape=group_shape) - self.lam * pen

    def describe(self) -> dict:
        d = dict(self.base.describe())
        d.update(
            {
                "reward": self.name,
                "penalty_lam": self.lam,
                "penalty_r0": self.r0,
                "penalty_start_dim": self.start_dim,
            }
        )
        return d


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def build_reward(cfg: dict, task, device: torch.device | str, group_size: int = 16, calib_n: int = 16384):
    """Build a reward from config and calibrate its scale on reference samples."""
    cfg = dict(cfg)
    name = cfg.pop("name")
    normalize = bool(cfg.pop("normalize", True))
    penalty_lam = float(cfg.pop("penalty_lam", 0.0))
    penalty_r0 = cfg.pop("penalty_r0", None)
    penalty_mode = str(cfg.pop("penalty_mode", "all"))
    g = torch.Generator(device=torch.device(device).type).manual_seed(int(cfg.pop("seed", 1234)))
    w = torch.randn(task.dim, generator=g, device=device)
    w = w / w.norm().clamp_min(1e-12)

    def center_from_cfg(c):
        if isinstance(c, (list, tuple)):
            v = torch.zeros(task.dim, device=device)
            v[: len(c)] = torch.tensor(c, device=device)
            return v
        if c == "mode":
            idx = int(cfg.get("mode_index", 0))
            return task.centers[idx].to(device)
        raise ValueError(f"unknown center spec {c!r}")

    if name == "linear":
        reward = LinearReward(w, normalize=normalize)
    elif name == "linear_unit":
        reward = UnitLinearReward(w, normalize=normalize)
    elif name == "quadratic":
        reward = QuadraticReward(w, normalize=normalize)
    elif name == "quadratic_unit":
        reward = UnitQuadraticReward(w, normalize=normalize)
    elif name == "cosine_exp":
        reward = CosineExpReward(w, kappa=float(cfg.get("kappa", 20.0)), normalize=normalize)
    elif name == "distance":
        reward = DistanceReward(center_from_cfg(cfg.get("center", "mode")), sigma=None, normalize=normalize)
    elif name == "gaussian_bump":
        reward = DistanceReward(
            center_from_cfg(cfg.get("center", "mode")),
            sigma=float(cfg.get("sigma", 0.3)),
            normalize=normalize,
        )
    elif name == "ring_radius":
        reward = RingRadiusReward(float(cfg["r_target"]), normalize=normalize)
    elif name in ("plane_bump", "plane_distance"):
        if "center" in cfg:
            c2 = torch.tensor(list(cfg["center"])[:2], device=device, dtype=torch.float32)
        else:
            idx = int(cfg.get("mode_index", 0))
            c2 = task.centers[idx, :2].to(device)
        reward = PlaneDistanceReward(
            c2,
            sigma=float(cfg.get("sigma", 0.3)) if name == "plane_bump" else None,
            normalize=normalize,
        )
    elif name == "cap":
        reward = CapIndicatorReward(
            w, tau=cfg.get("tau"), hit_frac=float(cfg.get("hit_frac", 0.1))
        )
    elif name == "group_topk":
        if "base" not in cfg:
            base = LinearReward(w, normalize=False)
        else:
            base_cfg = dict(cfg["base"])
            sub = build_reward(base_cfg, task, device, group_size=group_size, calib_n=calib_n)
            base = sub
        reward = GroupTopKReward(base, frac=float(cfg.get("frac", 0.25)))
    elif name == "quantized":
        base_cfg = dict(cfg["base"])
        base = build_reward(base_cfg, task, device, group_size=group_size, calib_n=calib_n)
        reward = QuantizedReward(base, levels=int(cfg.get("levels", 4)))
    else:
        raise ValueError(f"unknown reward: {name}")

    # Calibrate on reference samples (also freezes tau/thresholds where needed)
    gx = torch.Generator(device=torch.device(device).type).manual_seed(777)
    x_ref = task.sample(calib_n, generator=gx, device=device)
    reward.calibrate(x_ref, group_size=group_size)
    if penalty_lam > 0.0:
        if penalty_mode == "residual":
            start_dim = 2
            resid_sq = max(0, task.dim - 2) * float(getattr(task, "resid_std", 0.0)) ** 2
            default_r0 = resid_sq ** 0.5
        elif penalty_mode == "all":
            start_dim = 0
            default_r0 = float(task.expected_sq_norm()) ** 0.5
        else:
            raise ValueError(f"unknown penalty_mode {penalty_mode}")
        r0 = float(penalty_r0) if penalty_r0 is not None else default_r0
        reward = NormPenaltyReward(reward, penalty_lam, r0, start_dim=start_dim)
        reward.calibrate(x_ref, group_size=group_size)
    return reward
