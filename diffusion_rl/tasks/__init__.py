from __future__ import annotations

import dataclasses

from .base import Task
from .ring import RingMixture
from .sphere import SphereShell

__all__ = ["Task", "SphereShell", "RingMixture", "build_task"]


def build_task(cfg: dict) -> Task:
    name = cfg.get("name", "sphere")
    cls = {"sphere": SphereShell, "ring": RingMixture}.get(name)
    if cls is None:
        raise ValueError(f"unknown task: {name}")
    # ignore keys that belong to other tasks (e.g. radius/sigma left over from
    # the sphere template when switching to the ring task)
    valid = {f.name for f in dataclasses.fields(cls)}
    kwargs = {k: v for k, v in cfg.items() if k != "name" and k in valid}
    return cls(**kwargs)
