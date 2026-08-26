"""Performance / risk metrics for strategy comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ann_factor(periods_per_year: float = 365.0) -> float:
    return float(periods_per_year)


def max_drawdown(wealth: pd.Series) -> float:
    peak = wealth.cummax()
    dd = (peak - wealth) / peak.replace(0, np.nan)
    return float(dd.max())


def cagr(wealth: pd.Series, periods_per_year: float = 365.0) -> float:
    if len(wealth) < 2:
        return 0.0
    total = float(wealth.iloc[-1] / wealth.iloc[0])
    years = (len(wealth) - 1) / periods_per_year
    if years <= 0 or total <= 0:
        return 0.0
    return float(total ** (1.0 / years) - 1.0)


def annualized_vol(returns: pd.Series, periods_per_year: float = 365.0) -> float:
    return float(returns.std() * np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, periods_per_year: float = 365.0) -> float:
    vol = returns.std()
    if vol < 1e-12:
        return 0.0
    return float(np.sqrt(periods_per_year) * returns.mean() / vol)


def sortino(returns: pd.Series, periods_per_year: float = 365.0) -> float:
    downside = returns.clip(upper=0.0)
    ddev = float(np.sqrt((downside**2).mean()))
    if ddev < 1e-12:
        return 0.0
    return float(np.sqrt(periods_per_year) * returns.mean() / ddev)


def calmar(wealth: pd.Series, periods_per_year: float = 365.0) -> float:
    mdd = max_drawdown(wealth)
    if mdd < 1e-12:
        return 0.0
    return float(cagr(wealth, periods_per_year) / mdd)


def var_cvar(returns: pd.Series, alpha: float = 0.05) -> tuple[float, float]:
    if len(returns) == 0:
        return 0.0, 0.0
    q = float(returns.quantile(alpha))
    tail = returns[returns <= q]
    cvar = float(tail.mean()) if len(tail) else q
    return q, cvar


def compute_metrics(
    daily_history: pd.DataFrame,
    *,
    initial_capital: float,
    periods_per_year: float = 365.0,
    cost_col: str | None = None,
    turnover_col: str | None = None,
) -> dict[str, float]:
    wealth = daily_history["wealth"].astype(float)
    returns = daily_history["return"].astype(float)
    var95, cvar95 = var_cvar(returns, alpha=0.05)
    metrics = {
        "final_wealth": float(wealth.iloc[-1]),
        "cumulative_return": float(wealth.iloc[-1] / initial_capital - 1.0),
        "cagr": cagr(wealth, periods_per_year),
        "ann_vol": annualized_vol(returns, periods_per_year),
        "sharpe": sharpe(returns, periods_per_year),
        "sortino": sortino(returns, periods_per_year),
        "calmar": calmar(wealth, periods_per_year),
        "max_drawdown": max_drawdown(wealth),
        "var_95": var95,
        "cvar_95": cvar95,
    }
    if turnover_col and turnover_col in daily_history.columns:
        metrics["avg_turnover"] = float(daily_history[turnover_col].mean())
    if cost_col and cost_col in daily_history.columns:
        metrics["cumulative_cost_drag"] = float(daily_history[cost_col].sum())
    return metrics
