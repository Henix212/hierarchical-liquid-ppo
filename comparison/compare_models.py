"""
Compare Models A/B/C/D and Equal-Weight on the same OOS window.

  A — no-cost train
  B — cost-aware train
  C — no-cost train + turnover penalty
  D — cost-aware train + turnover penalty

Usage:
  python -m comparison.compare_models
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd

from comparison.equal_weight_benchmark import run_equal_weight_benchmark
from comparison.metrics import compute_metrics
from comparison.mvo_benchmarks import run_mvo_benchmarks
from shared.costs import CostModel
from shared.data_loaders import compute_forward_returns, load_prices
from shared.splits import SplitSpec, slice_by_split
from shared.utils import PROJECT_ROOT, ensure_dir, load_yaml, setup_logger


def run_btc_buy_hold(
    split_spec: SplitSpec,
    *,
    initial_capital: float,
    cost_model: CostModel,
    output_dir: Path,
    split: str = "test",
) -> pd.DataFrame:
    """Buy-and-hold bitcoin with a one-shot entry cost (same base_rate)."""
    prices = load_prices(assets=["bitcoin_1"])
    fwd = compute_forward_returns(prices[["bitcoin_1"]]).dropna(how="all")
    fwd = slice_by_split(fwd, split_spec, split).dropna()
    wealth = float(initial_capital)
    rows: list[dict] = []
    # Pay entry cost once (turnover = 1.0 into the single asset).
    entry_cost = cost_model.base_rate * 1.0
    wealth *= 1.0 - entry_cost
    for i, (dt, row) in enumerate(fwd.iterrows()):
        r = float(row.iloc[0])
        cost = entry_cost if i == 0 else 0.0
        turnover = 1.0 if i == 0 else 0.0
        wealth *= 1.0 + r
        rows.append(
            {
                "date": dt,
                "wealth": wealth,
                "return": r,
                "turnover": turnover,
                "cost": cost,
            }
        )
    history = pd.DataFrame(rows).set_index("date")
    ensure_dir(output_dir)
    history.to_csv(output_dir / "btc_buyhold_daily_history.csv")
    return history


def _load_strategy_daily(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return df


def _plot_equity(curves: dict[str, pd.Series], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, series in curves.items():
        ax.plot(series.index, series.values, label=name)
    ax.set_title("OOS Equity Curves (net of costs)")
    ax.set_ylabel("Wealth")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_drawdown(curves: dict[str, pd.Series], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, series in curves.items():
        peak = series.cummax()
        dd = (series - peak) / peak
        ax.plot(dd.index, dd.values, label=name)
    ax.set_title("OOS Drawdowns")
    ax.set_ylabel("Drawdown")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_turnover_cost(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cols = [c for c in ["avg_turnover", "cumulative_cost_drag"] if c in table.columns]
    if "avg_turnover" in table.columns:
        axes[0].bar(table["model"], table["avg_turnover"])
        axes[0].set_title("Average Turnover")
        axes[0].tick_params(axis="x", rotation=20)
    if "cumulative_cost_drag" in table.columns:
        axes[1].bar(table["model"], table["cumulative_cost_drag"])
        axes[1].set_title("Cumulative Cost Drag")
        axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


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

    out = ensure_dir(PROJECT_ROOT / "comparison" / "results")
    plots = ensure_dir(out / "plots")
    logger = setup_logger("comparison", out / "compare.log")

    # EW + BTC buy-and-hold benchmarks
    ew = run_equal_weight_benchmark(
        split_spec,
        initial_capital=initial_capital,
        rebalance_days=rebalance_days,
        cost_model=cost_model,
        output_dir=out,
        split="test",
    )
    btc = run_btc_buy_hold(
        split_spec,
        initial_capital=initial_capital,
        cost_model=cost_model,
        output_dir=out,
        split="test",
    )

    model_paths = {
        "A_no_cost": PROJECT_ROOT / "pipeline" / "no_transaction_costs" / "backtest" / "results",
        "B_cost_aware": PROJECT_ROOT / "pipeline" / "with_transaction_costs" / "backtest" / "results",
        "C_no_cost_turnover": PROJECT_ROOT / "pipeline" / "no_turnover_penalty" / "backtest" / "results",
        "D_cost_turnover": PROJECT_ROOT / "pipeline" / "with_turnover_penalty" / "backtest" / "results",
        "flat_lnn_B": PROJECT_ROOT / "pipeline" / "flat_lnn" / "backtest" / "results",
    }

    loaded: dict[str, pd.DataFrame] = {}
    for label, base_dir in model_paths.items():
        p = base_dir / "daily_history.csv"
        if not p.exists():
            logger.warning("Missing %s — skipping", p)
            continue
        df = _load_strategy_daily(p)
        weekly_p = base_dir / "weekly_history.csv"
        if "turnover" not in df.columns and weekly_p.exists():
            weekly = pd.read_csv(weekly_p, parse_dates=["date"]).set_index("date")
            df["turnover"] = weekly["turnover"].reindex(df.index, method="ffill").fillna(0.0)
            df["cost"] = weekly["rebalance_cost"].reindex(df.index, method="ffill").fillna(0.0)
        loaded[label] = df

    # MVO benchmarks
    mvo_out = ensure_dir(out / "mvo")
    mvo = run_mvo_benchmarks(
        split_spec,
        initial_capital=initial_capital,
        rebalance_days=rebalance_days,
        cost_model=cost_model,
        output_dir=mvo_out,
        split="test",
        ann=ann,
    )

    strategies = {
        **loaded,
        "equal_weight": ew,
        "btc_buy_hold": btc,
        "max_sharpe": mvo["max_sharpe"],
        "min_var": mvo["min_var"],
    }

    # Align all series to the common OOS window (intersection of dates).
    common_start = max(h.index.min() for h in strategies.values())
    common_end = min(h.index.max() for h in strategies.values())
    strategies = {
        name: hist.loc[(hist.index >= common_start) & (hist.index <= common_end)].copy()
        for name, hist in strategies.items()
    }
    logger.info(
        "Aligned comparison window %s → %s (%d days)",
        common_start.date(),
        common_end.date(),
        int((common_end - common_start).days) + 1,
    )

    rows = []
    curves = {}
    for name, hist in strategies.items():
        m = compute_metrics(
            hist,
            initial_capital=initial_capital,
            periods_per_year=ann,
            cost_col="cost" if "cost" in hist.columns else None,
            turnover_col="turnover" if "turnover" in hist.columns else None,
        )
        m["model"] = name
        rows.append(m)
        curves[name] = hist["wealth"]
        logger.info("%s | sharpe=%.3f cagr=%.3f mdd=%.3f", name, m["sharpe"], m["cagr"], m["max_drawdown"])

    table = pd.DataFrame(rows)
    cols = ["model"] + [c for c in table.columns if c != "model"]
    table = table[cols]
    table.to_csv(out / "comparison_table.csv", index=False)

    _plot_equity(curves, plots / "equity_curves.png")
    _plot_drawdown(curves, plots / "drawdowns.png")
    _plot_turnover_cost(table, plots / "turnover_cost.png")
    logger.info("Wrote %s", out / "comparison_table.csv")


if __name__ == "__main__":
    main()
