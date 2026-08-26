"""
Train per-cluster LNNs — cost-aware + turnover penalty in the loss (Model D).

Usage:
  python -m pipeline.with_turnover_penalty.lnn.train_lnn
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
        default=PROJECT_ROOT / "pipeline" / "with_turnover_penalty" / "lnn" / "config.yaml",
    )
    args = parser.parse_args()

    shared = load_yaml(args.shared_config)
    config = load_yaml(args.config)
    config["seed"] = shared.get("seed", 42)
    config["fee_bps"] = shared.get("costs", {}).get("fee_bps", 10.0) + shared.get(
        "costs", {}
    ).get("half_spread_bps", 5.0)

    set_seed(int(config["seed"]))
    weights_dir = PROJECT_ROOT / "pipeline" / "with_turnover_penalty" / "lnn" / "weights"
    logger = setup_logger("train_lnn_d", weights_dir / "train_all.log")
    split_spec = SplitSpec.from_config(shared["splits"])
    clusters = cluster_membership(load_clusters())

    dump_yaml(config, weights_dir / "config_used.yaml")
    metas = []
    for cid, assets in sorted(clusters.items()):
        logger.info("Training cost-aware+turnover cluster %s (%d assets)", cid, len(assets))
        meta = train_cluster_lnn(
            cid,
            assets,
            split_spec,
            weights_dir,
            config,
            cost_aware=True,
        )
        metas.append(meta)

    (weights_dir / "summary.json").write_text(json.dumps(metas, indent=2), encoding="utf-8")
    logger.info("Done. Trained %d clusters.", len(metas))


if __name__ == "__main__":
    main()
