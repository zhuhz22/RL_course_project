from .common import RLCtx, group_advantages, group_std_normalize

__all__ = ["RLCtx", "group_advantages", "group_std_normalize", "run_iteration", "ALGOS"]


def run_iteration(ctx: RLCtx) -> dict:
    name = ctx.cfg.algo.name
    from . import art, baselines, flow_grpo, nft

    if name == "flow_grpo":
        return flow_grpo.run_iteration(ctx)
    if name == "diffusion_nft":
        return nft.run_iteration(ctx)
    if name == "diffusion_art":
        return art.run_iteration(ctx)
    if name in ("rft", "rwr", "refl", "continue_pretrain"):
        return baselines.run_iteration(ctx, name)
    raise ValueError(f"unknown algorithm: {name}")


ALGOS = ["flow_grpo", "diffusion_nft", "diffusion_art", "rft", "rwr", "refl", "continue_pretrain"]
