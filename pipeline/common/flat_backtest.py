"""OOS backtest for a single flat LNN (no PPO meta-layer)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.common.lnn.inference import (
    allocate_cluster_history,
    cluster_daily_returns,
    load_frozen_cluster,
)
from shared.costs import CostModel
from shared.splits import SplitSpec
from shared.utils import ensure_dir, setup_logger


def run_flat_lnn_oos_backtest(
    weights_dir: Path,
    split_spec: SplitSpec,
    *,
    initial_capital: float,
    cost_model: CostModel,
    output_dir: Path,
    split: str = "test",
    cluster_id: int = 0,
) -> dict[str, Any]:
    """Daily LNN rebalancing backtest on the held-out split."""
    output_dir = ensure_dir(output_dir)
    logger = setup_logger("flat_lnn_backtest", output_dir / "backtest.log")

    frozen = load_frozen_cluster(cluster_id, weights_dir)
    daily_rets = cluster_daily_returns(
        frozen,
        split_spec=split_spec,
        split=split,
        cost_model=cost_model,
    )
    weights = allocate_cluster_history(frozen)
    start, end = split_spec.window(split)
    weights = weights.loc[(weights.index >= start) & (weights.index <= end)]
    daily_rets = daily_rets.reindex(weights.index)

    wealth = float(initial_capital)
    rows: list[dict[str, Any]] = []
    for dt in daily_rets.index:
        day_ret = float(daily_rets.loc[dt, "net_return"])
        turnover = float(daily_rets.loc[dt, "turnover"])
        cost = float(daily_rets.loc[dt, "cost"])
        wealth *= 1.0 + day_ret
        row: dict[str, Any] = {
            "date": dt,
            "wealth": wealth,
            "return": day_ret,
            "turnover": turnover,
            "cost": cost,
        }
        for asset, w in weights.loc[dt].items():
            row[f"w_{asset}"] = float(w)
        rows.append(row)

    daily = pd.DataFrame(rows).set_index("date")
    daily.to_csv(output_dir / "daily_history.csv")

    summary = {
        "split": split,
        "initial_capital": initial_capital,
        "final_wealth": float(daily["wealth"].iloc[-1]) if len(daily) else initial_capital,
        "total_return": float(daily["wealth"].iloc[-1] / initial_capital - 1.0)
        if len(daily)
        else 0.0,
        "avg_daily_turnover": float(daily["turnover"].mean()) if len(daily) else 0.0,
        "cumulative_cost": float(daily["cost"].sum()) if len(daily) else 0.0,
        "n_days": int(len(daily)),
        "n_assets": len(frozen.assets),
        "cost_model": {
            "fee_bps": cost_model.fee_bps,
            "half_spread_bps": cost_model.half_spread_bps,
            "impact_coef": cost_model.impact_coef,
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Flat LNN OOS done | final_wealth=%.2f | n_days=%d",
        summary["final_wealth"],
        summary["n_days"],
    )
    return summary
