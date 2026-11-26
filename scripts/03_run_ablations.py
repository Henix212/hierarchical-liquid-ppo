#!/usr/bin/env python
"""Run encoder / hierarchy / cost-awareness ablations for model B protocol."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common.lnn.param_count import DEFAULT_LAYER_SIZES
from scripts._common import results_tables_dir
from shared.utils import PROJECT_ROOT, load_yaml, setup_logger

ENCODER_MODELS = {
    "h_liquid_ppo": "configs/models/h_liquid_ppo.yaml",
    "h_lstm_ppo": "configs/models/h_lstm_ppo.yaml",
    "h_gru_ppo": "configs/models/h_gru_ppo.yaml",
    "h_mlp_ppo": "configs/models/h_mlp_ppo.yaml",
}


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def run_encoder_ablations(encoders: list[str], seed: int) -> list[dict]:
    rows: list[dict] = []
    for name in encoders:
        cfg_path = PROJECT_ROOT / ENCODER_MODELS[name]
        cfg = load_yaml(cfg_path)
        encoder = str(cfg.get("encoder_type", "cfc"))
        sizes = list(cfg.get("layer_sizes") or DEFAULT_LAYER_SIZES.get(encoder, [64, 64]))
        cmd = [
            sys.executable,
            "-m",
            "pipeline.run_walk_forward",
            "--variants",
            "B",
            "--encoder-type",
            encoder,
            "--layer-sizes",
            *[str(s) for s in sizes],
            "--run-name",
            name,
        ]
        # Patch seed via temporary shared config
        shared = load_yaml(PROJECT_ROOT / "shared" / "config.yaml")
        shared = dict(shared)
        shared["seed"] = int(seed)
        seed_cfg = PROJECT_ROOT / "results" / "checkpoints" / f"ablation_{name}_seed{seed}.yaml"
        seed_cfg.parent.mkdir(parents=True, exist_ok=True)
        from shared.utils import dump_yaml

        dump_yaml(shared, seed_cfg)
        cmd.extend(["--shared-config", str(seed_cfg)])
        _run(cmd)
        rows.append({"ablation": name, "encoder_type": encoder, "layer_sizes": sizes, "seed": seed})
    return rows


def run_cost_ablation(seed: int) -> list[dict]:
    """Train A (frictionless) and B (cost-aware); both use OOS costs in backtest.py."""
    shared = load_yaml(PROJECT_ROOT / "shared" / "config.yaml")
    shared = dict(shared)
    shared["seed"] = int(seed)
    from shared.utils import dump_yaml, ensure_dir

    seed_cfg = ensure_dir(PROJECT_ROOT / "results" / "checkpoints") / f"cost_ablation_seed{seed}.yaml"
    dump_yaml(shared, seed_cfg)
    _run(
        [
            sys.executable,
            "-m",
            "pipeline.run_walk_forward",
            "--variants",
            "A",
            "B",
            "--shared-config",
            str(seed_cfg),
        ]
    )
    return [
        {
            "ablation": "frictionless_train_A",
            "note": "Trained without frictions; OOS backtest always applies shared CostModel.",
            "seed": seed,
        },
        {
            "ablation": "cost_aware_train_B",
            "note": "Trained and evaluated with frictions.",
            "seed": seed,
        },
    ]


def run_flat_ppo(seed: int) -> list[dict]:
    shared = load_yaml(PROJECT_ROOT / "shared" / "config.yaml")
    shared = dict(shared)
    shared["seed"] = int(seed)
    from shared.utils import dump_yaml, ensure_dir

    seed_cfg = ensure_dir(PROJECT_ROOT / "results" / "checkpoints") / f"flat_ppo_seed{seed}.yaml"
    dump_yaml(shared, seed_cfg)
    _run(
        [
            sys.executable,
            "-m",
            "pipeline.flat_ppo.run_walk_forward",
            "--shared-config",
            str(seed_cfg),
        ]
    )
    return [{"ablation": "flat_liquid_ppo", "seed": seed}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--which",
        nargs="+",
        default=["encoders", "cost", "flat_ppo"],
        choices=["encoders", "cost", "flat_ppo", "all"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--encoders",
        nargs="+",
        default=list(ENCODER_MODELS.keys()),
        choices=list(ENCODER_MODELS.keys()),
    )
    args = parser.parse_args()
    which = set(args.which)
    if "all" in which:
        which = {"encoders", "cost", "flat_ppo"}

    logger = setup_logger("run_ablations", PROJECT_ROOT / "results" / "run_ablations.log")
    rows: list[dict] = []
    if "encoders" in which:
        logger.info("encoder ablations: %s", args.encoders)
        rows.extend(run_encoder_ablations(list(args.encoders), args.seed))
    if "cost" in which:
        logger.info("cost-awareness ablation A vs B")
        rows.extend(run_cost_ablation(args.seed))
    if "flat_ppo" in which:
        logger.info("flat liquid PPO ablation")
        rows.extend(run_flat_ppo(args.seed))

    out = results_tables_dir() / "ablations_manifest.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    logger.info("wrote %s (%d rows)", out, len(rows))


if __name__ == "__main__":
    main()
