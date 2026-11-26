"""
Market-regime labels (Bull / Bear / Sideways) from BTC returns, plus conditional metrics.

Usage:
  PYTHONPATH=. python -m comparison.regimes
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
from shared.data_loaders import compute_forward_returns, load_prices
from shared.splits import SplitSpec, slice_by_split
from shared.utils import PROJECT_ROOT, ensure_dir, load_yaml, setup_logger


def _btc_series(prices: pd.DataFrame | None = None) -> pd.Series:
    prices = prices if prices is not None else load_prices()
    cols = [c for c in prices.columns if "bitcoin" in str(c).lower()]
    if not cols:
        raise RuntimeError("No bitcoin column found for regime labeling.")
    fwd = compute_forward_returns(prices[[cols[0]]])[cols[0]].dropna()
    fwd.name = "btc"
    return fwd


def label_regimes(
    btc_returns: pd.Series,
    *,
    mom_window: int = 90,
    vol_window: int = 30,
    bull_mom: float = 0.10,
    bear_mom: float = -0.10,
    sideways_vol: float = 0.02,
) -> pd.Series:
    """
    Causal regime labels from trailing BTC momentum / vol.

    - Bull: trailing mom_window cumulative return > bull_mom
    - Bear: trailing mom_window cumulative return < bear_mom
    - Sideways: otherwise, or when realized vol is below sideways_vol
    """
    r = btc_returns.astype(float).sort_index()
    # Trailing cumulative return excluding current day (shift 1)
    cum = (1.0 + r).rolling(mom_window, min_periods=max(10, mom_window // 3)).apply(
        lambda x: float(np.prod(x) - 1.0), raw=True
    ).shift(1)
    vol = r.rolling(vol_window, min_periods=max(5, vol_window // 3)).std().shift(1)

    labels = pd.Series("Sideways", index=r.index, dtype=object)
    labels = labels.mask(cum > bull_mom, "Bull")
    labels = labels.mask(cum < bear_mom, "Bear")
    # Low-vol override toward Sideways when not in a strong trend
    low_vol = vol < sideways_vol
    mild = (cum >= bear_mom) & (cum <= bull_mom)
    labels = labels.mask(low_vol & mild, "Sideways")
    labels.name = "regime"
    return labels


def metrics_by_regime(
    daily_history: pd.DataFrame,
    regimes: pd.Series,
    *,
    initial_capital: float,
    periods_per_year: float = 365.0,
    strategy: str = "strategy",
) -> pd.DataFrame:
    hist = daily_history.copy()
    if not isinstance(hist.index, pd.DatetimeIndex):
        if "date" in hist.columns:
            hist = hist.set_index("date")
        hist.index = pd.to_datetime(hist.index)
    aligned = regimes.reindex(hist.index).fillna("Sideways")
    rows: list[dict] = []
    for regime, idx in aligned.groupby(aligned).groups.items():
        sub = hist.loc[idx]
        if len(sub) < 5 or "wealth" not in sub.columns:
            continue
        # Rebuild wealth path within regime for drawdown-style metrics
        rets = sub["return"].astype(float)
        wealth = float(initial_capital) * np.cumprod(1.0 + rets.to_numpy())
        sub2 = sub.copy()
        sub2["wealth"] = wealth
        m = compute_metrics(
            sub2,
            initial_capital=initial_capital,
            periods_per_year=periods_per_year,
            cost_col="cost" if "cost" in sub2.columns else None,
            turnover_col="turnover" if "turnover" in sub2.columns else None,
        )
        rows.append(
            {
                "strategy": strategy,
                "regime": str(regime),
                "n_days": int(len(sub2)),
                **m,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-config", type=Path, default=PROJECT_ROOT / "shared" / "config.yaml")
    parser.add_argument(
        "--histories",
        nargs="+",
        type=Path,
        default=None,
        help="daily_history.csv paths (default: model B stitched + baselines if present).",
    )
    args = parser.parse_args()
    shared = load_yaml(args.shared_config)
    split_spec = SplitSpec.from_config(shared["splits"])
    initial_capital = float(shared["initial_capital"])
    ann = float(shared.get("annualization_days", 365))

    logger = setup_logger("regimes", PROJECT_ROOT / "results" / "regimes.log")
    btc = _btc_series()
    btc_oos = slice_by_split(btc.to_frame(), split_spec, "test").iloc[:, 0]
    regimes = label_regimes(btc_oos)
    out_dir = ensure_dir(PROJECT_ROOT / "results" / "tables")
    regimes.to_csv(out_dir / "regime_labels.csv", header=True)

    defaults = [
        (
            "h_liquid_ppo_B",
            PROJECT_ROOT
            / "pipeline"
            / "with_transaction_costs"
            / "backtest"
            / "results"
            / "daily_history.csv",
        ),
        (
            "flat_liquid_ppo",
            PROJECT_ROOT / "pipeline" / "flat_ppo" / "backtest" / "results" / "daily_history.csv",
        ),
        (
            "equal_weight",
            PROJECT_ROOT
            / "comparison"
            / "results"
            / "baselines_bundle"
            / "equal_weight"
            / "ew_daily_history.csv",
        ),
    ]
    paths = args.histories
    items: list[tuple[str, Path]]
    if paths:
        items = [(p.stem, p) for p in paths]
    else:
        items = [(n, p) for n, p in defaults if p.exists()]

    frames = []
    for name, path in items:
        hist = pd.read_csv(path, parse_dates=True)
        if "date" in hist.columns:
            hist = hist.set_index("date")
        hist.index = pd.to_datetime(hist.index)
        frames.append(
            metrics_by_regime(
                hist,
                regimes,
                initial_capital=initial_capital,
                periods_per_year=ann,
                strategy=name,
            )
        )
        logger.info("regimes for %s", name)

    if frames:
        table = pd.concat(frames, ignore_index=True)
        out = out_dir / "regime_metrics.csv"
        table.to_csv(out, index=False)
        logger.info("wrote %s", out)
        print(table.to_string(index=False))
    else:
        logger.warning("No daily histories found; wrote regime labels only.")


if __name__ == "__main__":
    main()
