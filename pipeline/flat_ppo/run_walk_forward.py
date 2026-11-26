"""
Expanding walk-forward for flat PPO (no clustering / no per-cluster LNN).

PPO allocates weekly over a liquidity-filtered risk universe (+ optional cash).
Uses the same HierarchicalPortfolioEnv over raw asset returns.

Usage:
  PYTHONPATH=. python -m pipeline.flat_ppo.run_walk_forward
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

from pipeline.common.backtest import run_oos_backtest
from pipeline.common.lnn.universe import load_risk_universe
from pipeline.common.ppo.train import train_ppo
from pipeline.flat_ppo.panel import build_asset_returns_panel, select_top_assets_by_volume
from pipeline.run_walk_forward import FOLDS, _fold_split, _stitch_daily, _stitch_weekly
from shared.costs import CostModel
from shared.utils import PROJECT_ROOT, dump_yaml, ensure_dir, load_yaml, set_seed, setup_logger

BASE = PROJECT_ROOT / "pipeline" / "flat_ppo"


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
        "--ppo-only",
        action="store_true",
        help="Reuse existing panels; only retrain PPO + backtest.",
    )
    args = parser.parse_args()

    shared = load_yaml(args.shared_config)
    ppo_cfg = load_yaml(args.config)
    seed = int(shared.get("seed", 42))
    set_seed(seed)
    cost_model = CostModel.from_config(shared["costs"])
    initial_capital = float(shared.get("initial_capital", 10_000.0))
    rebalance_days = int(shared.get("ppo_rebalance_days", 7))
    embargo = int(shared["splits"].get("embargo_days", 30))
    min_coverage = float(shared.get("universe", {}).get("min_coverage", 0.70))
    max_assets = ppo_cfg.get("max_assets", 30)
    max_assets = int(max_assets) if max_assets is not None else None

    ppo_cfg = dict(ppo_cfg)
    ppo_cfg["seed"] = seed
    ppo_cfg["initial_capital"] = initial_capital
    ppo_cfg["rebalance_days"] = rebalance_days
    # Flat PPO: cash sleeve only (no LNN-stables hierarchy).
    ppo_cfg["safe_sleeve"] = "cash"
    ppo_cfg["safe_sleeve_train_as_cash"] = False

    logger = setup_logger("flat_ppo_walk_forward", PROJECT_ROOT / "pipeline" / "flat_ppo_walk_forward.log")

    fold_dailies: list[pd.DataFrame] = []
    fold_weeklies: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []

    for fold in FOLDS:
        name = fold["name"]
        split_spec = _fold_split(fold, embargo)
        fold_root = ensure_dir(BASE / "walk_forward" / f"fold_{name}")
        ppo_dir = ensure_dir(fold_root / "ppo")
        bt_dir = ensure_dir(fold_root / "backtest")

        if args.ppo_only:
            panel = pd.read_csv(
                ppo_dir / "asset_returns_panel.csv", index_col=0, parse_dates=True
            )
            assets = list(panel.columns)
        else:
            assets = load_risk_universe(split_spec, min_coverage=min_coverage)
            assets = select_top_assets_by_volume(
                assets, split_spec, max_assets=max_assets
            )
            (fold_root / "universe.json").write_text(
                json.dumps({"assets": assets, "n": len(assets)}, indent=2),
                encoding="utf-8",
            )
            panel = build_asset_returns_panel(assets)
            panel.to_csv(ppo_dir / "asset_returns_panel.csv")

        logger.info("=== flat_ppo fold %s | n_assets=%d | PPO ===", name, panel.shape[1])
        dump_yaml(ppo_cfg, ppo_dir / "config_used.yaml")
        train_ppo(
            panel,
            split_spec,
            ppo_dir,
            ppo_cfg,
            apply_costs=True,
            cost_model=cost_model,
            safe_sleeve_returns=None,
        )
        meta = json.loads((ppo_dir / "meta.json").read_text(encoding="utf-8"))
        summary = run_oos_backtest(
            panel,
            Path(meta["policy_path"]),
            Path(meta["vecnormalize_path"]),
            split_spec,
            initial_capital=initial_capital,
            rebalance_days=rebalance_days,
            cost_model=cost_model,
            output_dir=bt_dir,
            split="test",
            include_meta_cash=bool(meta.get("include_meta_cash", True)),
            cash_return=float(meta.get("cash_return", 0.0)),
            safe_sleeve_returns=None,
            regime_short=int(meta.get("regime_short", 7)),
            regime_long=int(meta.get("regime_long", 30)),
            reward_type=str(meta.get("reward_type", "sortino")),
            sortino_window=int(meta.get("sortino_window", 8)),
            action_ema_alpha=float(meta.get("action_ema_alpha", 1.0)),
            max_turnover_l1=float(meta.get("max_turnover_l1", 0.0)),
            max_cash_delta=float(meta.get("max_cash_delta", 0.0)),
        )
        summary["fold"] = name
        fold_summaries.append(summary)

        daily = pd.read_csv(bt_dir / "daily_history.csv", parse_dates=["date"]).set_index(
            "date"
        )
        weekly = pd.read_csv(
            bt_dir / "weekly_history.csv", parse_dates=["date"]
        ).set_index("date")
        fold_dailies.append(daily)
        fold_weeklies.append(weekly)

    stitched = _stitch_daily(fold_dailies, initial_capital)
    stitched_weekly = _stitch_weekly(fold_weeklies)
    out_bt = ensure_dir(BASE / "backtest" / "results")
    stitched.to_csv(out_bt / "daily_history.csv")
    stitched_weekly.to_csv(out_bt / "weekly_history.csv")
    stitched_summary = {
        "walk_forward": True,
        "model": "flat_liquid_ppo",
        "folds": fold_summaries,
        "initial_capital": initial_capital,
        "final_wealth": float(stitched["wealth"].iloc[-1]),
        "total_return": float(stitched["wealth"].iloc[-1] / initial_capital - 1.0),
        "n_days": int(len(stitched)),
    }
    (out_bt / "summary.json").write_text(
        json.dumps(stitched_summary, indent=2), encoding="utf-8"
    )
    (BASE / "walk_forward" / "fold_summaries.json").write_text(
        json.dumps(fold_summaries, indent=2), encoding="utf-8"
    )
    # Mirror into results/
    dest = ensure_dir(PROJECT_ROOT / "results" / "backtests" / "flat_liquid_ppo")
    stitched.to_csv(dest / "daily_history.csv")
    (dest / "summary.json").write_text(
        json.dumps(stitched_summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "Stitched flat_ppo | final_wealth=%.2f over %d days",
        stitched_summary["final_wealth"],
        stitched_summary["n_days"],
    )


if __name__ == "__main__":
    main()
