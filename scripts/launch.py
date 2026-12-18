"""Launch a batch of experiments from a YAML spec, across a pool of GPUs.

Spec format:
    base_config: configs/rl_template.yaml
    module: diffusion_rl.train_rl            # or diffusion_rl.train_pretrain / diffusion_rl.run_diagnostics
    output_dir: outputs/rl
    run:
      gpus: [3, 4, 5, 6]
      concurrent: 4
      skip_existing: true            # skip if <run_dir>/final.pt exists
      extra_args: []
    cases:
      - tag: grpo_sphere_linear_s0
        seed: 0
        overrides:
          algo.name: flow_grpo
          init_ckpt: outputs/pretrain_sphere_r1/seed0/ckpt_step500.pt
          reward.name: linear_unit
          task.name: sphere

Usage:
    PYTHONPATH=. python scripts/launch.py --spec experiments/pilot_sphere.yaml [--dry-run]
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path

import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--only", nargs="*", default=None, help="only run tags matching any of these substrings")
    args = p.parse_args()

    spec = yaml.safe_load(open(args.spec))
    base_config = spec["base_config"]
    module = spec.get("module", "diffusion_rl.train_rl")
    output_dir = spec.get("output_dir", "outputs/rl")
    run_cfg = spec.get("run", {})
    gpus = [str(g) for g in run_cfg.get("gpus", [0])]
    concurrent = int(run_cfg.get("concurrent", len(gpus)))
    skip_existing = bool(run_cfg.get("skip_existing", True))
    extra_args = [str(x) for x in run_cfg.get("extra_args", [])]
    max_iters = run_cfg.get("max_iterations")

    cases = spec["cases"]
    if args.only:
        cases = [c for c in cases if any(s in c["tag"] for s in args.only)]
    if max_iters:
        for c in cases:
            c.setdefault("overrides", {})["train.iterations"] = int(max_iters)

    logs_dir = Path(output_dir) / "_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    def build_cmd(case):
        seed = int(case.get("seed", 0))
        overrides = dict(case.get("overrides", {}))
        overrides["seed"] = seed
        if module == "diffusion_rl.train_rl":
            overrides.setdefault("output_dir", output_dir)
        cmd = [args.python, "-u", "-m", module, "--config", base_config, "--tag", case["tag"]]
        # pretrain uses --tag as well; run_diagnostics uses --tag/--ckpt
        if module == "diffusion_rl.run_diagnostics":
            cmd = [args.python, "-u", "-m", module, "--ckpt", str(case["ckpt"]),
                   "--out_dir", output_dir, "--tag", case["tag"]]
            cmd += [str(a) for a in case.get("args", [])]
            cmd += extra_args
            return cmd
        if overrides:
            kv = [f"{k}={v}" for k, v in overrides.items()]
            cmd += ["--set"] + kv
        cmd += extra_args
        return cmd

    def run_dir_for(case):
        seed = int(case.get("seed", 0))
        return Path(output_dir) / case["tag"] / f"seed{seed}"

    pending = []
    for case in cases:
        rd = run_dir_for(case)
        if module == "diffusion_rl.train_rl" and skip_existing and (rd / "final.pt").exists():
            print(f"[skip] {case['tag']} seed{case.get('seed',0)} (final.pt exists)")
            continue
        if module == "diffusion_rl.run_diagnostics" and skip_existing and (Path(output_dir) / case["tag"] / "diagnostics.json").exists():
            print(f"[skip] {case['tag']} (diagnostics.json exists)")
            continue
        pending.append(case)

    print(f"[launch] {len(pending)} runs, {concurrent} concurrent, gpus={gpus}")
    running = []
    failures = []
    gpu_cycle = itertools.cycle(gpus)

    def start(case):
        cmd = build_cmd(case)
        env = dict(**__import__("os").environ)
        env["CUDA_VISIBLE_DEVICES"] = next(gpu_cycle)
        env["PYTHONPATH"] = "."
        log_path = logs_dir / f"{case['tag']}_seed{case.get('seed', 0)}.log"
        manifest.append({"tag": case["tag"], "seed": case.get("seed", 0), "gpu": env["CUDA_VISIBLE_DEVICES"],
                         "cmd": cmd, "log": str(log_path)})
        print(f"[start] GPU{env['CUDA_VISIBLE_DEVICES']} {case['tag']} seed{case.get('seed',0)} -> {log_path}")
        if args.dry_run:
            return {"case": case, "proc": None, "log": log_path, "cmd": cmd}
        f = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=".")
        return {"case": case, "proc": proc, "log": log_path, "cmd": cmd, "fh": f}

    while pending or running:
        while pending and len(running) < concurrent:
            running.append(start(pending.pop(0)))
        time.sleep(2.0)
        still = []
        for r in running:
            if r["proc"] is None:
                continue
            rc = r["proc"].poll()
            if rc is None:
                still.append(r)
            else:
                if r.get("fh"):
                    r["fh"].close()
                status = "ok" if rc == 0 else f"FAILED(rc={rc})"
                print(f"[done] {r['case']['tag']} seed{r['case'].get('seed',0)} {status}")
                if rc != 0:
                    failures.append(r)
        running = still
        if args.dry_run:
            break

    Path(logs_dir / "manifest.json").write_text(__import__("json").dumps(manifest, indent=2))
    if failures:
        print(f"[launch] {len(failures)} failures:")
        for r in failures:
            print(f"  {r['case']['tag']} seed{r['case'].get('seed',0)}: {r['log']}")
        sys.exit(1)
    print("[launch] all runs finished")


if __name__ == "__main__":
    main()
