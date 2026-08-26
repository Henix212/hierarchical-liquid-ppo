"""
OOS backtest for the cost-aware training variant (evaluated WITH costs).

Usage:
  python -m pipeline.with_transaction_costs.backtest.run_oos_backtest
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common.backtest import run_oos_backtest
from pipeline.common.lnn.inference import build_lnn_returns_panel
from shared.costs import CostModel
from shared.data_loaders import cluster_membership, load_clusters
from shared.splits import SplitSpec
from shared.utils import PROJECT_ROOT, load_yaml, setup_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-config", type=Path, default=PROJECT_ROOT / "shared" / "config.yaml")
    args = parser.parse_args()
    shared = load_yaml(args.shared_config)
    split_spec = SplitSpec.from_config(shared["splits"])
    cost_model = CostModel.from_config(shared["costs"])

    base = PROJECT_ROOT / "pipeline" / "with_transaction_costs"
    lnn_weights = base / "lnn" / "weights"
    ppo_dir = base / "ppo" / "weights"
    out_dir = base / "backtest" / "results"
    logger = setup_logger("backtest_cost", out_dir / "run.log")

    meta = json.loads((ppo_dir / "meta.json").read_text(encoding="utf-8"))
    policy = Path(meta["policy_path"])
    vecnorm = Path(meta["vecnormalize_path"])
    include_meta_cash = bool(meta.get("include_meta_cash", False))
    cash_return = float(meta.get("cash_return", 0.0))

    cluster_ids = sorted(cluster_membership(load_clusters()).keys())
    panel = build_lnn_returns_panel(cluster_ids, lnn_weights, cost_model=cost_model)
    panel.to_csv(out_dir / "lnn_returns_panel_net.csv")

    safe = None
    if str(meta.get("safe_sleeve", "cash")).lower() == "ew_stables":
        from pipeline.common.lnn.stable_sleeve import ew_stable_sleeve_returns

        safe = ew_stable_sleeve_returns(index=panel.index)
        safe.to_frame("stable").to_csv(out_dir / "stable_sleeve_returns.csv")

    summary = run_oos_backtest(
        panel,
        policy,
        vecnorm,
        split_spec,
        initial_capital=float(shared["initial_capital"]),
        rebalance_days=int(shared.get("ppo_rebalance_days", 7)),
        cost_model=cost_model,
        output_dir=out_dir,
        split="test",
        include_meta_cash=include_meta_cash,
        cash_return=cash_return,
        safe_sleeve_returns=safe,
        regime_short=int(meta.get("regime_short", 7)),
        regime_long=int(meta.get("regime_long", 30)),
        reward_type=str(meta.get("reward_type", "sortino")),
        sortino_window=int(meta.get("sortino_window", 8)),
        action_ema_alpha=float(meta.get("action_ema_alpha", 1.0)),
        max_turnover_l1=float(meta.get("max_turnover_l1", 0.0)),
        max_cash_delta=float(meta.get("max_cash_delta", 0.0)),
    )
    logger.info("summary=%s", summary)


if __name__ == "__main__":
    main()
