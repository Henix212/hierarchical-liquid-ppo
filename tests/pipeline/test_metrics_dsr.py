"""Deflated Sharpe and seed aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from comparison.metrics import aggregate_seed_metrics, compute_metrics, deflated_sharpe_ratio


def test_deflated_sharpe_bounds():
    rng = np.random.default_rng(0)
    rets = pd.Series(rng.normal(0.001, 0.01, size=500))
    dsr = deflated_sharpe_ratio(rets, n_trials=10)
    assert 0.0 <= dsr <= 1.0


def test_compute_metrics_includes_dsr():
    idx = pd.date_range("2022-01-01", periods=100, freq="D")
    rets = pd.Series(0.001, index=idx)
    wealth = 10_000 * np.cumprod(1.0 + rets.to_numpy())
    hist = pd.DataFrame({"wealth": wealth, "return": rets}, index=idx)
    m = compute_metrics(hist, initial_capital=10_000.0, n_trials=5)
    assert "dsr" in m
    assert "sortino" in m
    assert "calmar" in m


def test_aggregate_seed_metrics():
    rows = [
        {"strategy": "A", "seed": 0, "sharpe": 1.0, "cagr": 0.1},
        {"strategy": "A", "seed": 1, "sharpe": 1.2, "cagr": 0.12},
        {"strategy": "B", "seed": 0, "sharpe": 0.5, "cagr": 0.05},
    ]
    out = aggregate_seed_metrics(rows)
    assert "sharpe_mean" in out.columns
    assert len(out) == 2
