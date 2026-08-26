"""Equal-weight weekly-rebalanced benchmark over the investable universe."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from shared.costs import CostModel
from shared.data_loaders import compute_forward_returns, load_clusters, load_prices
from shared.portfolio import drift_weights, turnover_l1
from shared.splits import SplitSpec, slice_by_split
from shared.utils import ensure_dir


def run_equal_weight_benchmark(
    split_spec: SplitSpec,
    *,
    initial_capital: float,
    rebalance_days: int,
    cost_model: CostModel,
    output_dir: Path,
    split: str = "test",
) -> pd.DataFrame:
    payload = load_clusters()
    assets = list(payload["assets"])
    prices = load_prices(assets=assets)
    fwd = compute_forward_returns(prices[assets]).dropna(how="all")
    fwd = slice_by_split(fwd, split_spec, split).dropna()

    n_assets = len(assets)
    target = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    weights = target.copy()
    wealth = float(initial_capital)
    rows: list[dict] = []
    days_since_rebalance = 0
    prev_weights = target.copy()

    for dt, row in fwd.iterrows():
        rets = row.to_numpy(dtype=np.float64)
        turnover = 0.0
        cost = 0.0
        if days_since_rebalance == 0:
            drifted = (
                drift_weights(prev_weights, np.asarray(rows[-1]["_rets"]))
                if rows
                else prev_weights.copy()
            )
            turnover = turnover_l1(target, drifted)
            cost = cost_model.base_rate * turnover
            wealth *= 1.0 - cost
            weights = target.copy()

        day_ret = float(weights @ rets)
        wealth *= 1.0 + day_ret
        rows.append(
            {
                "date": dt,
                "wealth": wealth,
                "return": day_ret,
                "turnover": turnover,
                "cost": cost,
                "_rets": rets,
            }
        )
        prev_weights = weights.copy()
        weights = drift_weights(weights, rets)
        days_since_rebalance = (days_since_rebalance + 1) % rebalance_days

    history = pd.DataFrame(rows).drop(columns=["_rets"]).set_index("date")
    ensure_dir(output_dir)
    history.to_csv(output_dir / "ew_daily_history.csv")
    return history
