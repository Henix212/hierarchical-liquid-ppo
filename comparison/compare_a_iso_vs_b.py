"""Compare A_iso (no-cost train) vs B (cost-aware train)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd

from comparison.metrics import compute_metrics
from shared.utils import ensure_dir, load_yaml


def _load_daily(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")


def _attach_weekly_fields(daily: pd.DataFrame, weekly_path: Path) -> pd.DataFrame:
    if weekly_path.exists():
        weekly = pd.read_csv(weekly_path, parse_dates=["date"]).set_index("date")
        if "turnover" not in daily.columns:
            daily["turnover"] = weekly["turnover"].reindex(daily.index, method="ffill").fillna(0.0)
        if "cost" not in daily.columns and "rebalance_cost" in weekly.columns:
            daily["cost"] = weekly["rebalance_cost"].reindex(daily.index, method="ffill").fillna(0.0)
    return daily


def _plot(curves: dict[str, pd.Series], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, s in curves.items():
        ax.plot(s.index, s.values, label=name)
    ax.set_title("OOS Equity Curves (A_iso vs B)")
    ax.set_ylabel("Wealth")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "equity_curves.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for name, s in curves.items():
        peak = s.cummax()
        dd = (s - peak) / peak
        ax.plot(dd.index, dd.values, label=name)
    ax.set_title("OOS Drawdowns (A_iso vs B)")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "drawdowns.png", dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-config", type=Path, default=ROOT / "shared" / "config.yaml")
    args = parser.parse_args()

    shared = load_yaml(args.shared_config)
    initial_capital = float(shared["initial_capital"])
    ann = float(shared.get("annualization_days", 365))

    out_dir = ensure_dir(ROOT / "comparison" / "results" / "a_iso_vs_b")

    a_daily = _load_daily(
        ROOT / "pipeline" / "no_transaction_costs" / "backtest" / "results" / "daily_history.csv"
    )
    b_daily = _load_daily(
        ROOT / "pipeline" / "with_transaction_costs" / "backtest" / "results" / "daily_history.csv"
    )
    a_daily = _attach_weekly_fields(
        a_daily,
        ROOT / "pipeline" / "no_transaction_costs" / "backtest" / "results" / "weekly_history.csv",
    )
    b_daily = _attach_weekly_fields(
        b_daily,
        ROOT / "pipeline" / "with_transaction_costs" / "backtest" / "results" / "weekly_history.csv",
    )

    rows = []
    for name, hist in [("a_iso_nocost_train", a_daily), ("b_cost_train", b_daily)]:
        m = compute_metrics(
            hist,
            initial_capital=initial_capital,
            periods_per_year=ann,
            cost_col="cost" if "cost" in hist.columns else None,
            turnover_col="turnover" if "turnover" in hist.columns else None,
        )
        m["model"] = name
        rows.append(m)

    table = pd.DataFrame(rows)
    cols = ["model"] + [c for c in table.columns if c != "model"]
    table = table[cols]
    table.to_csv(out_dir / "comparison_table.csv", index=False)

    _plot({"A_iso": a_daily["wealth"], "B": b_daily["wealth"]}, out_dir)
    print(table.to_string(index=False))
    print(f"Wrote {out_dir / 'comparison_table.csv'}")


if __name__ == "__main__":
    main()

