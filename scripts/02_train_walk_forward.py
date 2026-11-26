#!/usr/bin/env python
"""Multi-seed expanding walk-forward for hierarchical variants A–D."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common import load_base_env, results_tables_dir
from shared.utils import PROJECT_ROOT, dump_yaml, ensure_dir, load_yaml, setup_logger


def _run_one(seed: int, variants: list[str], ppo_only: bool) -> None:
    shared = load_yaml(PROJECT_ROOT / "shared" / "config.yaml")
    shared = dict(shared)
    shared["seed"] = int(seed)
    if "costs" in shared and isinstance(shared["costs"], dict):
        shared["costs"] = dict(shared["costs"])
        shared["costs"]["rng_seed"] = int(seed)

    seed_cfg = ensure_dir(PROJECT_ROOT / "results" / "checkpoints" / f"seed_{seed}")
    cfg_path = seed_cfg / "shared_config.yaml"
    dump_yaml(shared, cfg_path)

    cmd = [
        sys.executable,
        "-m",
        "pipeline.run_walk_forward",
        "--shared-config",
        str(cfg_path),
    ]
    if variants:
        cmd.extend(["--variants", *variants])
    if ppo_only:
        cmd.append("--ppo-only")
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--variants", nargs="+", default=["B"], help="Default B (cost-aware).")
    parser.add_argument("--ppo-only", action="store_true")
    parser.add_argument("--single-seed", type=int, default=None, help="Override: run one seed only.")
    args = parser.parse_args()

    base = load_base_env()
    seeds = (
        [int(args.single_seed)]
        if args.single_seed is not None
        else (args.seeds or list(base.get("seeds", [42])))
    )
    logger = setup_logger("train_walk_forward", PROJECT_ROOT / "results" / "train_walk_forward.log")
    logger.info("seeds=%s variants=%s", seeds, args.variants)

    for seed in seeds:
        logger.info("=== seed %s ===", seed)
        _run_one(seed, list(args.variants), args.ppo_only)

    summary = {"seeds": seeds, "variants": list(args.variants)}
    out = results_tables_dir() / "walk_forward_runs.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
