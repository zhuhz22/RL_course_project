"""Shared utilities: config, seeding, logging, checkpoints, EMA."""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class DotDict(dict):
    """dict with attribute access, recursively applied."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value

    def copy(self):
        return DotDict({k: _wrap(v) if isinstance(v, dict) else v for k, v in self.items()})

    def to_dict(self):
        return {k: _unwrap(v) for k, v in self.items()}


def _wrap(v: Any) -> Any:
    if isinstance(v, dict):
        return DotDict({k: _wrap(x) for k, x in v.items()})
    if isinstance(v, list):
        return [_wrap(x) for x in v]
    return v


def _unwrap(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _unwrap(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_unwrap(x) for x in v]
    return v


def load_config(path: str | Path) -> DotDict:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return _wrap(raw)


def save_config(cfg: DotDict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)


def apply_overrides(cfg: DotDict, overrides: Iterable[str]) -> DotDict:
    """Apply `a.b.c=value` overrides. Values parsed as YAML scalars."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, val = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            if p not in node or not isinstance(node[p], dict):
                node[p] = DotDict()
            node = node[p]
        node[parts[-1]] = _wrap(yaml.safe_load(val))
    return cfg


def cfg_get(cfg: dict, path: str, default: Any = None) -> Any:
    node = cfg
    for p in path.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


# ---------------------------------------------------------------------------
# Seeding / device
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str = "cuda") -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(name)


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    g = torch.Generator(device=device.type)
    g.manual_seed(int(seed))
    return g


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


class JsonlLogger:
    """Append-only JSONL metric log."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, row: Dict[str, Any]) -> None:
        clean = {}
        for k, v in row.items():
            if isinstance(v, (np.floating, np.integer)):
                v = v.item()
            if isinstance(v, torch.Tensor):
                v = v.detach().float().cpu().mean().item() if v.numel() > 1 else v.detach().float().cpu().item()
            clean[k] = v
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(clean) + "\n")


class TBLogger:
    """Thin tensorboard wrapper (import lazily so utilities stay light)."""

    def __init__(self, logdir: str | Path):
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir=str(logdir))

    def log(self, row: Dict[str, Any], step: int, prefix: str = "") -> None:
        for k, v in row.items():
            if isinstance(v, (int, float, np.floating, np.integer)):
                self.writer.add_scalar(f"{prefix}{k}" if prefix else k, float(v), step)
        self.writer.flush()

    def close(self) -> None:
        self.writer.close()


# ---------------------------------------------------------------------------
# Checkpoints / EMA
# ---------------------------------------------------------------------------


def copy_model(model: nn.Module) -> nn.Module:
    import copy

    new = copy.deepcopy(model)
    for p in new.parameters():
        p.requires_grad_(False)
    new.eval()
    return new


def freeze_model(model: nn.Module) -> nn.Module:
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def soft_update(target: nn.Module, source: nn.Module, keep: float) -> None:
    """target <- keep * target + (1 - keep) * source (no grad)."""
    with torch.no_grad():
        for pt, ps in zip(target.parameters(), source.parameters()):
            pt.data.mul_(keep).add_(ps.data, alpha=1.0 - keep)
        for bt, bs in zip(target.buffers(), source.buffers()):
            bt.data.copy_(bs.data)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    step: int = 0,
    cfg: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "step": step,
        "config": _unwrap(cfg) if cfg is not None else None,
        "extra": extra or {},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, str(path))


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    return torch.load(str(path), map_location=map_location, weights_only=False)


def load_model_state(
    model: nn.Module,
    path: str | Path,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict:
    payload = load_checkpoint(path, map_location=map_location)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state, strict=strict)
    return payload


# ---------------------------------------------------------------------------
# LR schedule / grad clip
# ---------------------------------------------------------------------------


def make_lr_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup: int = 0, schedule: str = "constant"):
    if schedule == "constant" and warmup <= 0:
        return None

    def fn(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if schedule == "cosine":
            prog = min(1.0, float(step - warmup) / max(1, total_steps - warmup))
            return 0.5 * (1.0 + math.cos(math.pi * prog))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def grad_norm_and_clip(params, max_norm: float) -> float:
    params = [p for p in params if p.grad is not None]
    if not params:
        return 0.0
    total = torch.sqrt(sum(p.grad.detach().pow(2).sum() for p in params))
    if max_norm > 0:
        coeff = float(min(1.0, max_norm / (float(total) + 1e-12)))
        if coeff < 1.0:
            for p in params:
                p.grad.detach().mul_(coeff)
    return float(total)


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def reset(self) -> None:
        self.t0 = time.time()

    @property
    def elapsed(self) -> float:
        return time.time() - self.t0


def make_run_dir(base: str | Path, tag: str, seed: int) -> Path:
    base = Path(base)
    run_dir = base / tag / f"seed{seed}"
    if run_dir.exists() and any(run_dir.iterdir()):
        # avoid clobbering previous runs
        i = 1
        while (base / tag / f"seed{seed}_r{i}").exists():
            i += 1
        run_dir = base / tag / f"seed{seed}_r{i}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def eta_from_noise_level(a: float) -> float:
    """Flow-GRPO noise level a (sigma_t = a*sqrt(t/(1-t))) -> DDIM eta."""
    return float(a) / math.sqrt(2.0)


def noise_level_from_eta(eta: float) -> float:
    return float(eta) * math.sqrt(2.0)


def fmt_float(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"
