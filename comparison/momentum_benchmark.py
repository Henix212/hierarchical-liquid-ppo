"""
Cross-sectional momentum benchmark for crypto universe.

At each rebalance: rank assets by trailing lookback return, long top quantile
(equal or rank weights), hold until next rebalance. Transaction costs applied.

Usage:
  PYTHONPATH=. python -m comparison.momentum_benchmark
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

from comparison.metrics import compute_metrics
from shared.costs import CostModel
from shared.data_loaders import compute_forward_returns, load_clusters, load_prices
from shared.portfolio import drift_weights, turnover_l1
from shared.splits import SplitSpec, slice_by_split
from shared.utils import PROJECT_ROOT, ensure_dir, load_yaml, setup_logger


def _momentum_weights(
    past_returns: pd.DataFrame,
    *,
    lookback: int,
    top_quantile: float,
    weight_scheme: str,
) -> np.ndarray:
    if len(past_returns) < max(2, lookback // 4):
        n = past_returns.shape[1]
        return np.full(n, 1.0 / max(n, 1))
    window = past_returns.iloc[-lookback:]
    score = (1.0 + window).prod(axis=0) - 1.0
    score = score.replace([np.inf, -np.inf], np.nan).fillna(-np.inf)
    q = float(np.clip(top_quantile, 0.05, 1.0))
    thresh = score.quantile(1.0 - q)
    selected = score[score >= thresh]
    if selected.empty:
        n = past_returns.shape[1]
        return np.full(n, 1.0 / max(n, 1))
    w = pd.Series(0.0, index=past_returns.columns, dtype=float)
    if weight_scheme == "equal":
        w.loc[selected.index] = 1.0 / len(selected)
    else:
        ranks = selected.rank(method="average")
        w.loc[selected.index] = ranks / ranks.sum()
    return w.to_numpy(dtype=np.float64)


def run_momentum_benchmark(
    split_spec: SplitSpec,
    *,
    initial_capital: float,
    rebalance_days: int,
    cost_model: CostModel,
    output_dir: Path,
    split: str = "test",
    lookback_days: int = 30,
    top_quantile: float = 0.3,
    weight_scheme: str = "rank",
) -> pd.DataFrame:
    payload = load_clusters()
    assets = list(payload["assets"])
    prices = load_prices(assets=assets)
    fwd = compute_forward_returns(prices[assets]).dropna(how="all").fillna(0.0)

    # Need lookback history before OOS — use train+val+test contiguous panel.
    full = fwd[assets]
    oos = slice_by_split(full, split_spec, split)
    wealth = float(initial_capital)
    rows: list[dict] = []
    days_since = 0
    target = np.full(len(assets), 1.0 / len(assets))
    weights = target.copy()
    prev_weights = target.copy()

    for dt, row in oos.iterrows():
        rets = row.to_numpy(dtype=np.float64)
        turnover = 0.0
        cost = 0.0
        if days_since == 0:
            hist = full.loc[:dt].iloc[:-1]  # strictly causal: exclude current day
            target = _momentum_weights(
                hist,
                lookback=lookback_days,
                top_quantile=top_quantile,
                weight_scheme=weight_scheme,
            )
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
        days_since = (days_since + 1) % rebalance_days

    history = pd.DataFrame(rows).drop(columns=["_rets"]).set_index("date")
    ensure_dir(output_dir)
    history.to_csv(output_dir / "momentum_daily_history.csv")
    return history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-config", type=Path, default=PROJECT_ROOT / "shared" / "config.yaml")
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--top-quantile", type=float, default=0.3)
    parser.add_argument("--weight-scheme", choices=["rank", "equal"], default="rank")
    args = parser.parse_args()
    shared = load_yaml(args.shared_config)
    split_spec = SplitSpec.from_config(shared["splits"])
    cost_model = CostModel.from_config(shared["costs"])
    out = ensure_dir(PROJECT_ROOT / "comparison" / "results" / "momentum")
    logger = setup_logger("momentum_benchmark", out / "run.log")
    hist = run_momentum_benchmark(
        split_spec,
        initial_capital=float(shared["initial_capital"]),
        rebalance_days=int(shared.get("ppo_rebalance_days", 7)),
        cost_model=cost_model,
        output_dir=out,
        lookback_days=args.lookback,
        top_quantile=args.top_quantile,
        weight_scheme=args.weight_scheme,
    )
    m = compute_metrics(
        hist,
        initial_capital=float(shared["initial_capital"]),
        periods_per_year=float(shared.get("annualization_days", 365)),
        cost_col="cost",
        turnover_col="turnover",
    )
    logger.info(
        "Momentum | sharpe=%.3f cagr=%.3f mdd=%.3f",
        m["sharpe"],
        m["cagr"],
        m["max_drawdown"],
    )


if __name__ == "__main__":
    main()
