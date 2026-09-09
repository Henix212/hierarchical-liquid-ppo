"""
Train a single flat LNN on the full risk universe (no clustering).

Usage:
  PYTHONPATH=. python -m pipeline.flat_lnn.train_lnn
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common.lnn.train import train_cluster_lnn
from pipeline.common.lnn.universe import load_risk_universe
from shared.splits import SplitSpec
from shared.utils import PROJECT_ROOT, dump_yaml, load_yaml, set_seed, setup_logger

FLAT_CLUSTER_ID = 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shared-config",
        type=Path,
        default=PROJECT_ROOT / "shared" / "config.yaml",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "pipeline" / "flat_lnn" / "config.yaml",
    )
    args = parser.parse_args()

    shared = load_yaml(args.shared_config)
    config = load_yaml(args.config)
    config["seed"] = shared.get("seed", 42)
    config["fee_bps"] = shared.get("costs", {}).get("fee_bps", 10.0) + shared.get(
        "costs", {}
    ).get("half_spread_bps", 0.0)

    set_seed(int(config["seed"]))
    weights_dir = PROJECT_ROOT / "pipeline" / "flat_lnn" / "weights"
    logger = setup_logger("train_flat_lnn", weights_dir / "train.log")
    split_spec = SplitSpec.from_config(shared["splits"])

    min_coverage = float(shared.get("universe", {}).get("min_coverage", 0.70))
    assets = load_risk_universe(split_spec, min_coverage=min_coverage)
    if len(assets) < 5:
        raise ValueError(f"Risk universe too small: {len(assets)} assets")

    dump_yaml(config, weights_dir / "config_used.yaml")
    logger.info("Training flat LNN on %d assets (cost-aware)", len(assets))
    meta = train_cluster_lnn(
        FLAT_CLUSTER_ID,
        assets,
        split_spec,
        weights_dir,
        config,
        cost_aware=True,
    )
    (weights_dir / "summary.json").write_text(json.dumps([meta], indent=2), encoding="utf-8")
    logger.info("Done. Saved flat LNN to %s", weights_dir / str(FLAT_CLUSTER_ID))


if __name__ == "__main__":
    main()
