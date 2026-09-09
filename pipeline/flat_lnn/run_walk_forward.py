"""
Expanding walk-forward for the flat LNN baseline (no clustering, no PPO).

Per fold: resolve risk universe → train single LNN → OOS year backtest → stitch.

Usage:
  PYTHONPATH=. python -m pipeline.flat_lnn.run_walk_forward
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from pipeline.common.flat_backtest import run_flat_lnn_oos_backtest
from pipeline.common.lnn.train import train_cluster_lnn
from pipeline.common.lnn.universe import load_risk_universe
from pipeline.run_walk_forward import FOLDS, _fold_split, _stitch_daily
from shared.costs import CostModel
from shared.splits import SplitSpec
from shared.utils import PROJECT_ROOT, dump_yaml, ensure_dir, load_yaml, set_seed, setup_logger

FLAT_CLUSTER_ID = 0
BASE = PROJECT_ROOT / "pipeline" / "flat_lnn"


def _train_flat_lnn(
    assets: list[str],
    split_spec: SplitSpec,
    lnn_config: dict[str, Any],
    weights_dir: Path,
) -> None:
    ensure_dir(weights_dir)
    dump_yaml(lnn_config, weights_dir / "config_used.yaml")
    meta = train_cluster_lnn(
        FLAT_CLUSTER_ID,
        assets,
        split_spec,
        weights_dir,
        lnn_config,
        cost_aware=True,
    )
    (weights_dir / "summary.json").write_text(json.dumps([meta], indent=2), encoding="utf-8")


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
        default=BASE / "config.yaml",
    )
    parser.add_argument(
        "--lnn-only",
        action="store_true",
        help="Reuse existing fold weights; only run backtests and stitch.",
    )
    args = parser.parse_args()

    shared = load_yaml(args.shared_config)
    lnn_cfg = load_yaml(args.config)
    seed = int(shared.get("seed", 42))
    set_seed(seed)
    cost_model = CostModel.from_config(shared["costs"])
    initial_capital = float(shared.get("initial_capital", 10_000.0))
    embargo = int(shared["splits"].get("embargo_days", 30))
    fee_bps_shared = float(shared.get("costs", {}).get("fee_bps", 50.0)) + float(
        shared.get("costs", {}).get("half_spread_bps", 0.0)
    )
    lnn_cfg["seed"] = seed
    lnn_cfg["fee_bps"] = fee_bps_shared
    min_coverage = float(shared.get("universe", {}).get("min_coverage", 0.70))

    logger = setup_logger("flat_lnn_walk_forward", PROJECT_ROOT / "pipeline" / "flat_lnn_walk_forward.log")

    fold_dailies: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []

    for fold in FOLDS:
        name = fold["name"]
        split_spec = _fold_split(fold, embargo)
        fold_root = ensure_dir(BASE / "walk_forward" / f"fold_{name}")
        lnn_dir = ensure_dir(fold_root / "lnn")
        bt_dir = ensure_dir(fold_root / "backtest")

        assets = load_risk_universe(split_spec, min_coverage=min_coverage)
        (fold_root / "universe.json").write_text(
            json.dumps({"assets": assets, "n_assets": len(assets)}, indent=2),
            encoding="utf-8",
        )
        logger.info("Fold %s | universe=%d assets", name, len(assets))

        if args.lnn_only:
            if not (lnn_dir / str(FLAT_CLUSTER_ID) / f"{FLAT_CLUSTER_ID}.pt").exists():
                raise FileNotFoundError(
                    f"Missing {lnn_dir / str(FLAT_CLUSTER_ID)}; run full walk-forward first"
                )
        else:
            logger.info("=== flat LNN fold %s | train ===", name)
            _train_flat_lnn(assets, split_spec, lnn_cfg, lnn_dir)

        logger.info("=== flat LNN fold %s | backtest ===", name)
        summary = run_flat_lnn_oos_backtest(
            lnn_dir,
            split_spec,
            initial_capital=initial_capital,
            cost_model=cost_model,
            output_dir=bt_dir,
            split="test",
        )
        summary["fold"] = name
        summary["n_assets"] = len(assets)
        fold_summaries.append(summary)

        daily = pd.read_csv(bt_dir / "daily_history.csv", parse_dates=["date"]).set_index("date")
        fold_dailies.append(daily)
        logger.info(
            "Fold %s | final_wealth=%.2f | avg_turnover=%.4f",
            name,
            summary["final_wealth"],
            summary.get("avg_daily_turnover", 0.0),
        )

    stitched = _stitch_daily(fold_dailies, initial_capital)
    out_bt = ensure_dir(BASE / "backtest" / "results")
    stitched.to_csv(out_bt / "daily_history.csv")

    stitched_summary = {
        "walk_forward": True,
        "folds": fold_summaries,
        "initial_capital": initial_capital,
        "final_wealth": float(stitched["wealth"].iloc[-1]),
        "total_return": float(stitched["wealth"].iloc[-1] / initial_capital - 1.0),
        "avg_daily_turnover": float(stitched["turnover"].mean())
        if "turnover" in stitched.columns
        else 0.0,
        "cumulative_cost": float(stitched["cost"].sum()) if "cost" in stitched.columns else 0.0,
        "n_days": int(len(stitched)),
    }
    (out_bt / "summary.json").write_text(json.dumps(stitched_summary, indent=2), encoding="utf-8")
    (BASE / "walk_forward" / "fold_summaries.json").write_text(
        json.dumps(fold_summaries, indent=2), encoding="utf-8"
    )
    logger.info(
        "Stitched flat LNN | final_wealth=%.2f over %d days",
        stitched_summary["final_wealth"],
        stitched_summary["n_days"],
    )


if __name__ == "__main__":
    main()
