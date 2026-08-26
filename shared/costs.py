"""Transaction cost and slippage models shared by training and OOS evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from shared.portfolio import drift_weights, turnover_l1


def cost_rate_from_bps(transaction_cost_bps: float) -> float:
    if transaction_cost_bps < 0.0:
        raise ValueError("transaction_cost_bps must be >= 0.")
    return transaction_cost_bps / 10_000.0


@dataclass(frozen=True)
class CostModel:
    """One-way proportional fee + optional square-root market impact."""

    fee_bps: float = 10.0
    half_spread_bps: float = 5.0
    impact_coef: float = 0.1
    volume_lookback: int = 20
    rng_seed: int | None = 42

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CostModel":
        return cls(
            fee_bps=float(config.get("fee_bps", 10.0)),
            half_spread_bps=float(config.get("half_spread_bps", 5.0)),
            impact_coef=float(config.get("impact_coef", 0.1)),
            volume_lookback=int(config.get("volume_lookback", 20)),
            rng_seed=config.get("rng_seed", 42),
        )

    @property
    def base_rate(self) -> float:
        return cost_rate_from_bps(self.fee_bps + self.half_spread_bps)


def proportional_cost(turnover: float, cost_bps: float) -> float:
    return cost_rate_from_bps(cost_bps) * float(turnover)


def slippage_rate(
    trade_notional: float,
    adv: float,
    *,
    half_spread_bps: float,
    impact_coef: float,
) -> float:
    """Half-spread + sqrt(trade / ADV) impact, returned as a decimal rate."""
    base = cost_rate_from_bps(half_spread_bps)
    if adv <= 0.0 or trade_notional <= 0.0:
        return base
    impact = impact_coef * np.sqrt(trade_notional / adv)
    return float(base + impact)


def apply_turnover_cost(
    gross_return: float,
    turnover: float,
    model: CostModel,
) -> tuple[float, float]:
    cost = model.base_rate * float(turnover)
    return float(gross_return) - cost, cost


def apply_inter_cluster_costs(
    gross_returns: np.ndarray,
    weights: np.ndarray,
    model: CostModel,
    *,
    initial_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gross = gross_returns.astype(np.float64)
    weights = weights.astype(np.float64)
    n_days = len(gross)
    if weights.shape[0] != n_days:
        raise ValueError("weights rows must match gross_returns length.")

    net = gross.copy()
    turnover = np.zeros(n_days, dtype=np.float64)
    costs = np.zeros(n_days, dtype=np.float64)
    prev = (
        initial_weights.astype(np.float64).copy()
        if initial_weights is not None
        else np.full(weights.shape[1], 1.0 / weights.shape[1], dtype=np.float64)
    )
    for t in range(n_days):
        turnover[t] = turnover_l1(weights[t], prev)
        costs[t] = model.base_rate * turnover[t]
        net[t] = gross[t] - costs[t]
        prev = weights[t].copy()
    return net, turnover, costs


def ew_net_returns_from_asset_matrix(
    asset_returns: np.ndarray,
    model: CostModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_days, n_assets = asset_returns.shape
    if n_assets == 0:
        raise ValueError("asset_returns must have at least one asset.")
    equal_weights = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    net = np.zeros(n_days, dtype=np.float64)
    turnover = np.zeros(n_days, dtype=np.float64)
    costs = np.zeros(n_days, dtype=np.float64)
    prev = equal_weights.copy()
    for t in range(n_days):
        if t > 0:
            drifted = drift_weights(prev, asset_returns[t - 1])
            turnover[t] = turnover_l1(equal_weights, drifted)
        else:
            turnover[t] = turnover_l1(equal_weights, prev)
        costs[t] = model.base_rate * turnover[t]
        net[t] = float(asset_returns[t] @ equal_weights) - costs[t]
        prev = equal_weights.copy()
    return net, turnover, costs


def rolling_dollar_volume(
    prices: pd.DataFrame,
    volumes: pd.DataFrame,
    lookback: int,
) -> pd.DataFrame:
    dollar = prices.astype(float) * volumes.astype(float)
    return dollar.rolling(lookback, min_periods=max(1, lookback // 2)).mean()


def wealth_from_returns(returns: np.ndarray, initial_capital: float) -> np.ndarray:
    return initial_capital * np.cumprod(1.0 + returns.astype(np.float64))
