"""Performance / risk metrics for strategy comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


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


def deflated_sharpe_ratio(
    returns: pd.Series,
    *,
    periods_per_year: float = 365.0,
    n_trials: int = 1,
    sharpe_benchmark: float = 0.0,
) -> float:
    """
    Deflated Sharpe Ratio (Bailey & López de Prado).

    Adjusts observed Sharpe for non-normality and multiple testing (`n_trials`).
    Returns the Probabilistic Sharpe Ratio vs a selection-bias-adjusted benchmark.
    """
    r = returns.dropna().astype(float)
    n = int(len(r))
    if n < 3:
        return 0.0
    sr = sharpe(r, periods_per_year)
    # Moments under non-IID / non-normal returns
    mu = float(r.mean())
    sigma = float(r.std(ddof=1))
    if sigma < 1e-12:
        return 0.0
    # Skew / kurtosis of non-annualized returns; SR is annualized → rescale
    skew = float(r.skew())
    kurt = float(r.kurtosis() + 3.0)  # Pearson kurtosis
    sr_period = mu / sigma
    # Variance of the Sharpe estimator (Lo 2002 / Bailey-LdP)
    sr_var = (
        1.0
        - skew * sr_period
        + ((kurt - 1.0) / 4.0) * sr_period**2
    ) / max(n - 1, 1)
    sr_var = max(float(sr_var), 1e-12)
    # Expected max Sharpe under n_trials nulls (Euler-Mascheroni approx.)
    n_trials = max(int(n_trials), 1)
    em = 0.5772156649
    sr_0 = sharpe_benchmark
    if n_trials > 1:
        sr_0 = float(
            sharpe_benchmark
            + np.sqrt(sr_var)
            * ((1.0 - em) * norm.ppf(1.0 - 1.0 / n_trials) + em * norm.ppf(1.0 - 1.0 / (n_trials * np.e)))
        )
    # Annualize SR_period for comparison with annualized `sr`
    ann_factor = np.sqrt(periods_per_year)
    sr_obs = sr_period * ann_factor
    sr_0_ann = sr_0 * ann_factor if abs(sr_0) < 5 else sr_0
    # If sr_0 was already built from period-scale sqrt(sr_var), keep period then annualize both
    z = (sr_obs - sr_0_ann) / (np.sqrt(sr_var) * ann_factor + 1e-12)
    return float(norm.cdf(z))


def compute_metrics(
    daily_history: pd.DataFrame,
    *,
    initial_capital: float,
    periods_per_year: float = 365.0,
    cost_col: str | None = None,
    turnover_col: str | None = None,
    n_trials: int = 1,
) -> dict[str, float]:
    wealth = daily_history["wealth"].astype(float)
    returns = daily_history["return"].astype(float)
    var95, cvar95 = var_cvar(returns, alpha=0.05)
    metrics: dict[str, float] = {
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
        "dsr": deflated_sharpe_ratio(
            returns, periods_per_year=periods_per_year, n_trials=n_trials
        ),
    }
    if turnover_col and turnover_col in daily_history.columns:
        metrics["avg_turnover"] = float(daily_history[turnover_col].mean())
    if cost_col and cost_col in daily_history.columns:
        metrics["cumulative_cost_drag"] = float(daily_history[cost_col].sum())
    return metrics


def aggregate_seed_metrics(rows: list[dict[str, Any]], *, key_cols: list[str] | None = None) -> pd.DataFrame:
    """Aggregate per-seed metric rows into mean ± std by strategy keys."""
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    keys = key_cols or [c for c in ("strategy", "model", "ablation") if c in frame.columns]
    if not keys:
        keys = [frame.columns[0]]
    metric_cols = [
        c
        for c in frame.columns
        if c not in keys and c != "seed" and pd.api.types.is_numeric_dtype(frame[c])
    ]
    grouped = frame.groupby(keys, dropna=False)
    mean = grouped[metric_cols].mean().add_suffix("_mean")
    std = grouped[metric_cols].std().add_suffix("_std")
    return mean.join(std).reset_index()
