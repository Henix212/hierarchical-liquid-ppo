"""
Train per-cluster LNNs — no transaction costs, but with turnover penalty in the loss (Model C).

Usage:
  python -m pipeline.no_turnover_penalty.lnn.train_lnn
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common.lnn.train import train_cluster_lnn
from shared.data_loaders import cluster_membership, load_clusters
from shared.splits import SplitSpec
from shared.utils import PROJECT_ROOT, dump_yaml, load_yaml, set_seed, setup_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-config", type=Path, default=PROJECT_ROOT / "shared" / "config.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "pipeline" / "no_turnover_penalty" / "lnn" / "config.yaml",
    )
    args = parser.parse_args()

    shared = load_yaml(args.shared_config)
    config = load_yaml(args.config)
    config["seed"] = shared.get("seed", 42)
    # fee_bps is set to 0 so no monetary cost is charged — only the turnover_cost_weight term acts.
    config["fee_bps"] = 0.0

    set_seed(int(config["seed"]))
    weights_dir = PROJECT_ROOT / "pipeline" / "no_turnover_penalty" / "lnn" / "weights"
    logger = setup_logger("train_lnn_c", weights_dir / "train_all.log")
    split_spec = SplitSpec.from_config(shared["splits"])
    clusters = cluster_membership(load_clusters())

    dump_yaml(config, weights_dir / "config_used.yaml")
    metas = []
    for cid, assets in sorted(clusters.items()):
        logger.info("Training cluster %s (%d assets)", cid, len(assets))
        # cost_aware=False → fee_rate=0 (no monetary cost).
        # turnover_penalty_only=True → turnover_cost_weight from config acts as pure regularizer.
        meta = train_cluster_lnn(
            cid,
            assets,
            split_spec,
            weights_dir,
            config,
            cost_aware=False,
            turnover_penalty_only=True,
        )
        metas.append(meta)

    (weights_dir / "summary.json").write_text(json.dumps(metas, indent=2), encoding="utf-8")
    logger.info("Done. Trained %d clusters.", len(metas))


if __name__ == "__main__":
    main()
