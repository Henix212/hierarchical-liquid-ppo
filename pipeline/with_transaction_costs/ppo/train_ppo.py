"""
Build cost-aware LNN returns panel + train PPO with costs in the reward.

Usage:
  python -m pipeline.with_transaction_costs.ppo.train_ppo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common.lnn.inference import build_lnn_returns_panel
from pipeline.common.lnn.stable_sleeve import ew_stable_sleeve_returns
from pipeline.common.ppo.train import train_ppo
from shared.costs import CostModel
from shared.data_loaders import cluster_membership, load_clusters
from shared.splits import SplitSpec
from shared.utils import PROJECT_ROOT, dump_yaml, load_yaml, set_seed, setup_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-config", type=Path, default=PROJECT_ROOT / "shared" / "config.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "pipeline" / "with_transaction_costs" / "ppo" / "config.yaml",
    )
    args = parser.parse_args()

    shared = load_yaml(args.shared_config)
    config = load_yaml(args.config)
    config["seed"] = int(shared.get("seed", 42))
    config["initial_capital"] = float(shared.get("initial_capital", 10_000))
    config["rebalance_days"] = int(shared.get("ppo_rebalance_days", 7))

    set_seed(config["seed"])
    split_spec = SplitSpec.from_config(shared["splits"])
    cost_model = CostModel.from_config(shared["costs"])

    lnn_weights = PROJECT_ROOT / "pipeline" / "with_transaction_costs" / "lnn" / "weights"
    ppo_dir = PROJECT_ROOT / "pipeline" / "with_transaction_costs" / "ppo" / "weights"
    logger = setup_logger("ppo_cost", ppo_dir / "train.log")

    clusters = cluster_membership(load_clusters())
    cluster_ids = sorted(clusters.keys())

    logger.info("Building LNN returns panel (net of costs) for clusters %s", cluster_ids)
    panel = build_lnn_returns_panel(
        cluster_ids,
        lnn_weights,
        split_spec=None,
        split="all",
        cost_model=cost_model,
    )
    panel.to_csv(ppo_dir / "lnn_returns_panel.csv")
    safe = None
    if str(config.get("safe_sleeve", "cash")).lower() == "ew_stables":
        safe = ew_stable_sleeve_returns(index=panel.index)
        safe.to_frame("stable").to_csv(ppo_dir / "stable_sleeve_returns.csv")
    dump_yaml(config, ppo_dir / "config_used.yaml")

    train_ppo(
        panel,
        split_spec,
        ppo_dir,
        config,
        apply_costs=True,
        cost_model=cost_model,
        safe_sleeve_returns=safe,
    )
    logger.info("PPO training complete")


if __name__ == "__main__":
    main()
