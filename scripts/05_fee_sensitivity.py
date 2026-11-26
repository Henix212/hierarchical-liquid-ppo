#!/usr/bin/env python
"""
Fee-sensitivity sweep: replay OOS execution under fee_bps in {5,10,15,20,30,50}.

For strategies with a fixed target-weight history (baselines) or recorded weekly
weights, costs are recomputed without retraining. For hierarchical model B, if a
stitched daily history with turnover is available, net returns are adjusted by
delta-cost relative to the training fee assumption.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from comparison.equal_weight_benchmark import run_equal_weight_benchmark
from comparison.hrp_benchmark import run_hrp_benchmark
from comparison.metrics import compute_metrics
from comparison.momentum_benchmark import run_momentum_benchmark
from comparison.mvo_benchmarks import run_mvo_benchmarks
from scripts._common import load_base_env, results_tables_dir
from shared.costs import CostModel
from shared.splits import SplitSpec
from shared.utils import PROJECT_ROOT, ensure_dir, load_yaml, setup_logger


def _replay_history_with_fee(
    hist: pd.DataFrame,
    *,
    base_fee_bps: float,
    new_fee_bps: float,
    initial_capital: float,
) -> pd.DataFrame:
    """
    Replay wealth using sleeve `return` (gross of fees) and turnover-implied costs.

    Hierarchical daily histories store sleeve return separately from rebalance cost;
    turnover is mapped onto rebalance days. `base_fee_bps` is unused when `return`
    is already gross (kept for API symmetry).
    """
    h = hist.copy()
    if not isinstance(h.index, pd.DatetimeIndex):
        if "date" in h.columns:
            h = h.set_index("date")
        h.index = pd.to_datetime(h.index)
    if "turnover" not in h.columns:
        raise ValueError("history must include turnover for fee replay")
    _ = base_fee_bps
    turnover = h["turnover"].astype(float).fillna(0.0)
    new_cost = (new_fee_bps / 10_000.0) * turnover
    rets = h["return"].astype(float).to_numpy()
    costs = new_cost.to_numpy()
    wealth = float(initial_capital)
    wealths = []
    net_rets = []
    for r, c in zip(rets, costs):
        if c > 0:
            wealth *= 1.0 - float(c)
        wealth *= 1.0 + float(r)
        # Effective net return vs previous wealth path for metrics
        wealths.append(wealth)
    # Reconstruct per-period net returns from wealth path
    w = np.asarray(wealths, dtype=float)
    prev = np.concatenate([[initial_capital], w[:-1]])
    net_rets = w / np.maximum(prev, 1e-12) - 1.0
    out = h.copy()
    out["return"] = net_rets
    out["cost"] = new_cost
    out["wealth"] = w
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-config", type=Path, default=PROJECT_ROOT / "shared" / "config.yaml")
    parser.add_argument(
        "--fee-bps",
        nargs="+",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        help="Only replay model-B history if present.",
    )
    args = parser.parse_args()

    shared = load_yaml(args.shared_config)
    base_env = load_base_env()
    fee_grid = args.fee_bps or list(base_env.get("fee_sensitivity_bps", [5, 10, 15, 20, 30, 50]))
    split_spec = SplitSpec.from_config(shared["splits"])
    base_costs = dict(shared["costs"])
    base_fee = float(base_costs.get("fee_bps", 50.0))
    initial_capital = float(shared["initial_capital"])
    rebalance_days = int(shared.get("ppo_rebalance_days", 7))
    ann = float(shared.get("annualization_days", 365))

    logger = setup_logger("fee_sensitivity", PROJECT_ROOT / "results" / "fee_sensitivity.log")
    rows: list[dict] = []

    model_b_daily = (
        PROJECT_ROOT
        / "pipeline"
        / "with_transaction_costs"
        / "backtest"
        / "results"
        / "daily_history.csv"
    )
    model_b_weekly = (
        PROJECT_ROOT
        / "pipeline"
        / "with_transaction_costs"
        / "backtest"
        / "results"
        / "weekly_history.csv"
    )
    if model_b_daily.exists() and model_b_weekly.exists():
        daily = pd.read_csv(model_b_daily, parse_dates=True)
        weekly = pd.read_csv(model_b_weekly, parse_dates=True)
        if "date" in daily.columns:
            daily = daily.set_index("date")
        if "date" in weekly.columns:
            weekly = weekly.set_index("date")
        daily.index = pd.to_datetime(daily.index)
        weekly.index = pd.to_datetime(weekly.index)
        # Map weekly turnover onto rebalance days (0 elsewhere).
        turnover = pd.Series(0.0, index=daily.index, dtype=float)
        for dt, row in weekly.iterrows():
            # attach turnover on the matching day or next available daily index
            if dt in turnover.index:
                turnover.loc[dt] = float(row.get("turnover", 0.0))
            else:
                idx = turnover.index.searchsorted(dt)
                if idx < len(turnover.index):
                    turnover.iloc[idx] = float(row.get("turnover", 0.0))
        hist = daily.copy()
        hist["turnover"] = turnover
        # Recover approximate net return already after base fee on rebalance days
        for fee in fee_grid:
            replayed = _replay_history_with_fee(
                hist,
                base_fee_bps=base_fee,
                new_fee_bps=float(fee),
                initial_capital=initial_capital,
            )
            m = compute_metrics(
                replayed,
                initial_capital=initial_capital,
                periods_per_year=ann,
                cost_col="cost",
                turnover_col="turnover",
            )
            rows.append({"strategy": "h_liquid_ppo_B", "fee_bps": float(fee), **m})
            logger.info("B replay fee=%s sharpe=%.3f", fee, m["sharpe"])
    elif model_b_daily.exists():
        logger.warning("model B weekly_history missing; cannot replay fees from turnover")

    if not args.skip_baselines:
        for fee in fee_grid:
            cm = CostModel.from_config({**base_costs, "fee_bps": float(fee)})
            out = ensure_dir(PROJECT_ROOT / "results" / "backtests" / "fee_sweep" / f"fee_{int(fee)}")

            ew = run_equal_weight_benchmark(
                split_spec,
                initial_capital=initial_capital,
                rebalance_days=rebalance_days,
                cost_model=cm,
                output_dir=out / "ew",
            )
            m = compute_metrics(ew, initial_capital=initial_capital, periods_per_year=ann, cost_col="cost", turnover_col="turnover")
            rows.append({"strategy": "equal_weight", "fee_bps": float(fee), **m})

            mvo = run_mvo_benchmarks(
                split_spec,
                initial_capital=initial_capital,
                rebalance_days=rebalance_days,
                cost_model=cm,
                output_dir=out / "mvo",
                use_ledoit_wolf=True,
            )
            for name, hist in mvo.items():
                m = compute_metrics(hist, initial_capital=initial_capital, periods_per_year=ann, cost_col="cost", turnover_col="turnover")
                rows.append({"strategy": name, "fee_bps": float(fee), **m})

            hrp = run_hrp_benchmark(
                split_spec,
                initial_capital=initial_capital,
                rebalance_days=rebalance_days,
                cost_model=cm,
                output_dir=out / "hrp",
            )
            m = compute_metrics(hrp, initial_capital=initial_capital, periods_per_year=ann, cost_col="cost", turnover_col="turnover")
            rows.append({"strategy": "hrp", "fee_bps": float(fee), **m})

            mom = run_momentum_benchmark(
                split_spec,
                initial_capital=initial_capital,
                rebalance_days=rebalance_days,
                cost_model=cm,
                output_dir=out / "momentum",
            )
            m = compute_metrics(mom, initial_capital=initial_capital, periods_per_year=ann, cost_col="cost", turnover_col="turnover")
            rows.append({"strategy": "momentum", "fee_bps": float(fee), **m})
            logger.info("baselines done for fee=%s", fee)

    table = pd.DataFrame(rows)
    out_csv = results_tables_dir() / "fee_sensitivity.csv"
    table.to_csv(out_csv, index=False)
    logger.info("wrote %s (%d rows)", out_csv, len(table))
    if len(table):
        print(table.groupby(["strategy", "fee_bps"])["sharpe"].mean().unstack(fill_value=np.nan))


if __name__ == "__main__":
    main()
