#!/usr/bin/env python
"""Run classical financial baselines and write results/tables/baselines.csv."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from comparison.equal_weight_benchmark import run_equal_weight_benchmark
from comparison.hrp_benchmark import run_hrp_benchmark
from comparison.metrics import compute_metrics
from comparison.momentum_benchmark import run_momentum_benchmark
from comparison.mvo_benchmarks import run_mvo_benchmarks
from scripts._common import results_backtests_dir, results_tables_dir
from shared.costs import CostModel
from shared.data_loaders import compute_forward_returns, load_prices
from shared.splits import SplitSpec, slice_by_split
from shared.utils import PROJECT_ROOT, ensure_dir, load_yaml, setup_logger


def _btc_buy_hold(
    split_spec: SplitSpec,
    *,
    initial_capital: float,
    output_dir: Path,
) -> pd.DataFrame:
    prices = load_prices()
    btc_cols = [c for c in prices.columns if "bitcoin" in c.lower() or c.lower().startswith("btc")]
    if not btc_cols:
        # fallback common id
        candidates = [c for c in prices.columns if "bitcoin" in str(c).lower()]
        btc_cols = candidates
    if not btc_cols:
        raise RuntimeError("No BTC column found in price panel.")
    col = btc_cols[0]
    fwd = compute_forward_returns(prices[[col]]).dropna()
    oos = slice_by_split(fwd, split_spec, "test")[col]
    wealth = float(initial_capital)
    rows = []
    for dt, r in oos.items():
        wealth *= 1.0 + float(r)
        rows.append({"date": dt, "wealth": wealth, "return": float(r), "turnover": 0.0, "cost": 0.0})
    hist = pd.DataFrame(rows).set_index("date")
    ensure_dir(output_dir)
    hist.to_csv(output_dir / "btc_buy_hold_daily_history.csv")
    return hist


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shared-config",
        type=Path,
        default=PROJECT_ROOT / "shared" / "config.yaml",
    )
    parser.add_argument(
        "--baselines-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "baselines.yaml",
    )
    args = parser.parse_args()

    shared = load_yaml(args.shared_config)
    bl = load_yaml(args.baselines_config) if args.baselines_config.exists() else {}
    split_spec = SplitSpec.from_config(shared["splits"])
    cost_model = CostModel.from_config(shared["costs"])
    initial_capital = float(shared["initial_capital"])
    rebalance_days = int(bl.get("rebalance_days", shared.get("ppo_rebalance_days", 7)))
    ann = float(shared.get("annualization_days", 365))

    logger = setup_logger("run_baselines", PROJECT_ROOT / "results" / "run_baselines.log")
    out_root = ensure_dir(PROJECT_ROOT / "comparison" / "results" / "baselines_bundle")
    rows: list[dict] = []

    # Equal weight
    ew = run_equal_weight_benchmark(
        split_spec,
        initial_capital=initial_capital,
        rebalance_days=rebalance_days,
        cost_model=cost_model,
        output_dir=out_root / "equal_weight",
    )
    m = compute_metrics(ew, initial_capital=initial_capital, periods_per_year=ann, cost_col="cost", turnover_col="turnover")
    rows.append({"strategy": "equal_weight", **m})

    # MVO
    mvo_cfg = bl.get("mvo", {})
    mvo = run_mvo_benchmarks(
        split_spec,
        initial_capital=initial_capital,
        rebalance_days=rebalance_days,
        cost_model=cost_model,
        output_dir=out_root / "mvo",
        use_ledoit_wolf=bool(mvo_cfg.get("use_ledoit_wolf", True)),
    )
    for name, hist in mvo.items():
        m = compute_metrics(hist, initial_capital=initial_capital, periods_per_year=ann, cost_col="cost", turnover_col="turnover")
        rows.append({"strategy": name, **m})

    # HRP
    hrp_cfg = bl.get("hrp", {})
    hrp = run_hrp_benchmark(
        split_spec,
        initial_capital=initial_capital,
        rebalance_days=rebalance_days,
        cost_model=cost_model,
        output_dir=out_root / "hrp",
        linkage_method=str(hrp_cfg.get("linkage", "single")),
    )
    m = compute_metrics(hrp, initial_capital=initial_capital, periods_per_year=ann, cost_col="cost", turnover_col="turnover")
    rows.append({"strategy": "hrp", **m})

    # Momentum
    mom_cfg = bl.get("momentum", {})
    mom = run_momentum_benchmark(
        split_spec,
        initial_capital=initial_capital,
        rebalance_days=rebalance_days,
        cost_model=cost_model,
        output_dir=out_root / "momentum",
        lookback_days=int(mom_cfg.get("lookback_days", 30)),
        top_quantile=float(mom_cfg.get("top_quantile", 0.3)),
        weight_scheme=str(mom_cfg.get("weight_scheme", "rank")),
    )
    m = compute_metrics(mom, initial_capital=initial_capital, periods_per_year=ann, cost_col="cost", turnover_col="turnover")
    rows.append({"strategy": "momentum", **m})

    # BTC
    btc = _btc_buy_hold(split_spec, initial_capital=initial_capital, output_dir=out_root / "btc")
    m = compute_metrics(btc, initial_capital=initial_capital, periods_per_year=ann, cost_col="cost", turnover_col="turnover")
    rows.append({"strategy": "btc_buy_hold", **m})

    table = pd.DataFrame(rows)
    out_csv = results_tables_dir() / "baselines.csv"
    table.to_csv(out_csv, index=False)
    # Mirror histories
    dest = results_backtests_dir() / "baselines"
    ensure_dir(dest)
    for name, hist in [
        ("equal_weight", ew),
        ("hrp", hrp),
        ("momentum", mom),
        ("btc_buy_hold", btc),
        *mvo.items(),
    ]:
        hist.to_csv(dest / f"{name}_daily_history.csv")

    (results_tables_dir() / "baselines_manifest.json").write_text(
        json.dumps({"n_strategies": len(rows), "path": str(out_csv)}, indent=2),
        encoding="utf-8",
    )
    logger.info("wrote %s", out_csv)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
