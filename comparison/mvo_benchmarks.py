"""
Max-Sharpe and Minimum-Variance portfolio benchmarks (OOS backtest).

Weights are estimated once on the TRAIN+VAL window using historical covariance
and mean returns, then held fixed through the OOS test period. Weekly rebalancing
back to fixed target weights with transaction costs.

Optimisation is done with scipy (no external portfolio library required).

Usage:
  python -m comparison.mvo_benchmarks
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
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from comparison.metrics import compute_metrics
from shared.costs import CostModel
from shared.data_loaders import compute_forward_returns, load_clusters, load_prices
from shared.portfolio import drift_weights, turnover_l1
from shared.splits import SplitSpec, slice_by_split
from shared.utils import PROJECT_ROOT, ensure_dir, load_yaml, setup_logger


def _covariance(
    returns: pd.DataFrame,
    *,
    use_ledoit_wolf: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mu, cov) estimated on the given returns panel."""
    clean = returns.dropna()
    mu = clean.mean().to_numpy(dtype=np.float64)
    if use_ledoit_wolf and clean.shape[0] > clean.shape[1] + 2:
        lw = LedoitWolf().fit(clean.to_numpy(dtype=np.float64))
        cov = np.asarray(lw.covariance_, dtype=np.float64)
    else:
        cov = clean.cov().to_numpy(dtype=np.float64)
    return mu, cov


# ---------------------------------------------------------------------------
# MVO solvers
# ---------------------------------------------------------------------------

def _min_var_weights(cov: np.ndarray, n: int) -> np.ndarray:
    """Minimum-variance portfolio (long-only, fully invested)."""
    def objective(w):
        return w @ cov @ w

    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds = [(0.0, 1.0)] * n
    w0 = np.full(n, 1.0 / n)
    res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints,
                   options={"ftol": 1e-12, "maxiter": 1000})
    return res.x if res.success else w0


def _max_sharpe_weights(mu: np.ndarray, cov: np.ndarray, n: int, rf: float = 0.0) -> np.ndarray:
    """Maximum-Sharpe portfolio (long-only, fully invested)."""
    excess = mu - rf

    def neg_sharpe(w):
        port_ret = float(w @ excess)
        port_vol = float(np.sqrt(w @ cov @ w + 1e-12))
        return -port_ret / port_vol

    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds = [(0.0, 1.0)] * n
    w0 = np.full(n, 1.0 / n)
    res = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=constraints,
                   options={"ftol": 1e-12, "maxiter": 1000})
    return res.x if res.success else w0


# ---------------------------------------------------------------------------
# Backtest engine (fixed target weights, weekly rebalance, with costs)
# ---------------------------------------------------------------------------

def _backtest_fixed_weights(
    returns_oos: pd.DataFrame,
    target_weights: np.ndarray,
    *,
    initial_capital: float,
    rebalance_days: int,
    cost_model: CostModel,
) -> pd.DataFrame:
    weights = target_weights.copy()
    wealth = float(initial_capital)
    rows: list[dict] = []
    days_since_rebalance = 0
    prev_weights = target_weights.copy()

    for dt, row in returns_oos.iterrows():
        rets = row.to_numpy(dtype=np.float64)
        turnover = 0.0
        cost = 0.0
        if days_since_rebalance == 0:
            drifted = (
                drift_weights(prev_weights, np.asarray(rows[-1]["_rets"]))
                if rows
                else prev_weights.copy()
            )
            turnover = turnover_l1(target_weights, drifted)
            cost = cost_model.base_rate * turnover
            wealth *= 1.0 - cost
            weights = target_weights.copy()

        day_ret = float(weights @ rets)
        wealth *= 1.0 + day_ret
        rows.append({
            "date": dt,
            "wealth": wealth,
            "return": day_ret,
            "turnover": turnover,
            "cost": cost,
            "_rets": rets,
        })
        prev_weights = weights.copy()
        weights = drift_weights(weights, rets)
        days_since_rebalance = (days_since_rebalance + 1) % rebalance_days

    return pd.DataFrame(rows).drop(columns=["_rets"]).set_index("date")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_mvo_benchmarks(
    split_spec: SplitSpec,
    *,
    initial_capital: float,
    rebalance_days: int,
    cost_model: CostModel,
    output_dir: Path,
    split: str = "test",
    ann: float = 365.0,
    use_ledoit_wolf: bool = True,
) -> dict[str, pd.DataFrame]:
    """Return dict with keys 'max_sharpe' and 'min_var', each a daily history DataFrame."""
    payload = load_clusters()
    assets = list(payload["assets"])
    prices = load_prices(assets=assets)
    fwd = compute_forward_returns(prices[assets]).dropna(how="all")

    # Estimate parameters on TRAIN split (+ VAL if available)
    train_returns = slice_by_split(fwd, split_spec, "train")[assets].dropna()
    mu, cov = _covariance(train_returns, use_ledoit_wolf=use_ledoit_wolf)
    n = len(assets)

    w_minvar = _min_var_weights(cov, n)
    w_maxsharpe = _max_sharpe_weights(mu, cov, n)

    oos_returns = slice_by_split(fwd, split_spec, split)[assets].dropna()

    ensure_dir(output_dir)

    # Save portfolio weights
    pd.DataFrame({
        "asset": assets,
        "max_sharpe": w_maxsharpe,
        "min_var": w_minvar,
    }).to_csv(output_dir / "mvo_weights.csv", index=False)

    results = {}
    for name, w in [("max_sharpe", w_maxsharpe), ("min_var", w_minvar)]:
        hist = _backtest_fixed_weights(
            oos_returns, w,
            initial_capital=initial_capital,
            rebalance_days=rebalance_days,
            cost_model=cost_model,
        )
        hist.to_csv(output_dir / f"{name}_daily_history.csv")
        results[name] = hist

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-config", type=Path, default=PROJECT_ROOT / "shared" / "config.yaml")
    args = parser.parse_args()
    shared = load_yaml(args.shared_config)
    split_spec = SplitSpec.from_config(shared["splits"])
    cost_model = CostModel.from_config(shared["costs"])
    initial_capital = float(shared["initial_capital"])
    rebalance_days = int(shared.get("ppo_rebalance_days", 7))
    ann = float(shared.get("annualization_days", 365))

    out = ensure_dir(PROJECT_ROOT / "comparison" / "results" / "mvo")
    logger = setup_logger("mvo_benchmarks", out / "run.log")

    results = run_mvo_benchmarks(
        split_spec,
        initial_capital=initial_capital,
        rebalance_days=rebalance_days,
        cost_model=cost_model,
        output_dir=out,
        split="test",
        ann=ann,
        use_ledoit_wolf=True,
    )

    for name, hist in results.items():
        m = compute_metrics(
            hist, initial_capital=initial_capital, periods_per_year=ann,
            cost_col="cost", turnover_col="turnover",
        )
        logger.info("%s | sharpe=%.3f cagr=%.3f mdd=%.3f", name, m["sharpe"], m["cagr"], m["max_drawdown"])


if __name__ == "__main__":
    main()
