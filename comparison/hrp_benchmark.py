"""
Hierarchical Risk Parity (HRP) portfolio benchmark (López de Prado).

Estimate covariance on TRAIN, allocate once, weekly rebalance OOS with costs.

Usage:
  PYTHONPATH=. python -m comparison.hrp_benchmark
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
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from clustering.src.clustering import condensed_distance
from clustering.src.feature_engineering import correlation_distance
from comparison.metrics import compute_metrics
from comparison.mvo_benchmarks import _backtest_fixed_weights
from shared.costs import CostModel
from shared.data_loaders import compute_forward_returns, load_clusters, load_prices
from shared.splits import SplitSpec, slice_by_split
from shared.utils import PROJECT_ROOT, ensure_dir, load_yaml, setup_logger


def _get_quasi_diag(link: np.ndarray) -> list[int]:
    return list(leaves_list(link))


def _cluster_var(cov: np.ndarray, items: list[int]) -> float:
    sub = cov[np.ix_(items, items)]
    w = 1.0 / np.maximum(np.diag(sub), 1e-12)
    w = w / w.sum()
    return float(w @ sub @ w)


def _recursive_bisection(cov: np.ndarray, sorted_items: list[int]) -> pd.Series:
    w = pd.Series(1.0, index=sorted_items, dtype=float)
    clusters: list[list[int]] = [list(sorted_items)]
    while True:
        clusters = [
            c[j:k]
            for c in clusters
            for j, k in ((0, len(c) // 2), (len(c) // 2, len(c)))
            if len(c) > 1
        ]
        if not clusters:
            break
        for i in range(0, len(clusters), 2):
            if i + 1 >= len(clusters):
                break
            left, right = clusters[i], clusters[i + 1]
            var_l = _cluster_var(cov, left)
            var_r = _cluster_var(cov, right)
            alpha = 1.0 - var_l / (var_l + var_r + 1e-12)
            w.loc[left] *= alpha
            w.loc[right] *= 1.0 - alpha
    return w


def hrp_weights(returns: pd.DataFrame, *, linkage_method: str = "single") -> np.ndarray:
    """Long-only HRP weights from a returns panel (rows=time, cols=assets)."""
    clean = returns.dropna(how="any")
    if clean.shape[0] < 10 or clean.shape[1] < 2:
        n = returns.shape[1]
        return np.full(n, 1.0 / max(n, 1), dtype=np.float64)

    cov = clean.cov().to_numpy(dtype=np.float64)
    corr = clean.corr().fillna(0.0)
    dist = correlation_distance(corr)
    condensed = condensed_distance(dist)
    link = linkage(condensed, method=linkage_method)
    sort_ix = _get_quasi_diag(link)
    w = _recursive_bisection(cov, sort_ix)
    out = np.zeros(len(clean.columns), dtype=np.float64)
    for idx, weight in w.items():
        out[int(idx)] = float(weight)
    # Align to full `returns` columns (zeros for dropped assets).
    series = pd.Series(out, index=clean.columns)
    aligned = series.reindex(returns.columns).fillna(0.0).to_numpy(dtype=np.float64)
    s = float(aligned.sum())
    if s <= 1e-12:
        return np.full(len(aligned), 1.0 / len(aligned))
    return aligned / s


def run_hrp_benchmark(
    split_spec: SplitSpec,
    *,
    initial_capital: float,
    rebalance_days: int,
    cost_model: CostModel,
    output_dir: Path,
    split: str = "test",
    linkage_method: str = "single",
) -> pd.DataFrame:
    payload = load_clusters()
    assets = list(payload["assets"])
    prices = load_prices(assets=assets)
    fwd = compute_forward_returns(prices[assets]).dropna(how="all")

    train_returns = slice_by_split(fwd, split_spec, "train")[assets].dropna(how="all")
    # Drop assets with too many NaNs in train
    train_returns = train_returns.dropna(axis=1, thresh=max(30, train_returns.shape[0] // 4))
    assets_ok = list(train_returns.columns)
    w = hrp_weights(train_returns[assets_ok], linkage_method=linkage_method)

    oos = slice_by_split(fwd, split_spec, split)[assets_ok].dropna(how="all").fillna(0.0)
    ensure_dir(output_dir)
    pd.DataFrame({"asset": assets_ok, "weight": w}).to_csv(
        output_dir / "hrp_weights.csv", index=False
    )
    hist = _backtest_fixed_weights(
        oos,
        w,
        initial_capital=initial_capital,
        rebalance_days=rebalance_days,
        cost_model=cost_model,
    )
    hist.to_csv(output_dir / "hrp_daily_history.csv")
    return hist


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-config", type=Path, default=PROJECT_ROOT / "shared" / "config.yaml")
    parser.add_argument("--linkage", type=str, default="single")
    args = parser.parse_args()
    shared = load_yaml(args.shared_config)
    split_spec = SplitSpec.from_config(shared["splits"])
    cost_model = CostModel.from_config(shared["costs"])
    out = ensure_dir(PROJECT_ROOT / "comparison" / "results" / "hrp")
    logger = setup_logger("hrp_benchmark", out / "run.log")
    hist = run_hrp_benchmark(
        split_spec,
        initial_capital=float(shared["initial_capital"]),
        rebalance_days=int(shared.get("ppo_rebalance_days", 7)),
        cost_model=cost_model,
        output_dir=out,
        linkage_method=args.linkage,
    )
    m = compute_metrics(
        hist,
        initial_capital=float(shared["initial_capital"]),
        periods_per_year=float(shared.get("annualization_days", 365)),
        cost_col="cost",
        turnover_col="turnover",
    )
    logger.info("HRP | sharpe=%.3f cagr=%.3f mdd=%.3f", m["sharpe"], m["cagr"], m["max_drawdown"])


if __name__ == "__main__":
    main()
