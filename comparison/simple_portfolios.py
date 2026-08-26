"""Build simple OOS portfolios with transaction costs (return-best + volume-best)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comparison.metrics import compute_metrics
from shared.costs import CostModel
from shared.data_loaders import (
    cluster_membership,
    compute_forward_returns,
    load_clusters,
    load_prices,
    load_volumes,
)
from shared.portfolio import drift_weights, turnover_l1
from shared.splits import SplitSpec, slice_by_split
from shared.utils import ensure_dir, load_yaml, setup_logger


def _select_best_asset(cluster_returns: pd.DataFrame) -> str:
    growth = (1.0 + cluster_returns.fillna(0.0)).prod(axis=0)
    return str(growth.idxmax())


def _select_best_volume(
    cluster_assets: list[str],
    prices: pd.DataFrame,
    volumes: pd.DataFrame,
    split_spec: SplitSpec,
) -> str:
    px = slice_by_split(prices[cluster_assets], split_spec, "train").astype(float)
    vol = slice_by_split(volumes[cluster_assets], split_spec, "train").astype(float)
    adv = (px * vol).mean()
    return str(adv.idxmax())


def _simulate_portfolio(
    returns: pd.DataFrame,
    *,
    initial_capital: float,
    cost_model: CostModel,
    rebalance_days: int | None,
    force_initial_rebalance_cost: bool = True,
) -> pd.DataFrame:
    if returns.empty:
        raise ValueError("Cannot simulate an empty return matrix.")

    data = returns.astype(float).fillna(0.0)
    n_assets = data.shape[1]
    target = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    weights = target.copy()
    wealth = float(initial_capital)
    days_since_rebalance = 0
    rows: list[dict[str, float | pd.Timestamp]] = []

    for t, (dt, row) in enumerate(data.iterrows()):
        should_rebalance = t == 0 or (
            rebalance_days is not None and days_since_rebalance >= rebalance_days
        )
        turnover = 0.0
        cost = 0.0
        if should_rebalance:
            if t == 0 and force_initial_rebalance_cost:
                turnover = 1.0
            else:
                turnover = turnover_l1(target, weights)
            cost = cost_model.base_rate * turnover
            wealth *= 1.0 - cost
            weights = target.copy()
            days_since_rebalance = 0

        rets = row.to_numpy(dtype=np.float64)
        day_ret = float(weights @ rets)
        wealth *= 1.0 + day_ret
        weights = drift_weights(weights, rets)
        days_since_rebalance += 1

        rows.append(
            {
                "date": dt,
                "wealth": wealth,
                "return": day_ret,
                "turnover": turnover,
                "cost": cost,
            }
        )

    return pd.DataFrame(rows).set_index("date")


def _plot_equity(curves: dict[str, pd.Series], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, series in curves.items():
        ax.plot(series.index, series.values, label=name)
    ax.set_title("Simple Portfolios OOS - Equity Curves")
    ax.set_ylabel("Wealth")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_drawdowns(curves: dict[str, pd.Series], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, series in curves.items():
        peak = series.cummax()
        dd = (series - peak) / peak
        ax.plot(dd.index, dd.values, label=name)
    ax.set_title("Simple Portfolios OOS - Drawdowns")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_return_vol_mdd(table: pd.DataFrame, path: Path) -> None:
    names = table["portfolio"].tolist()
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].bar(x, table["cumulative_return"].to_numpy())
    axes[0].set_title("Cumulative return")
    axes[0].set_xticks(x, names, rotation=70, ha="right", fontsize=7)

    axes[1].bar(x, table["ann_vol"].to_numpy())
    axes[1].set_title("Annualized vol")
    axes[1].set_xticks(x, names, rotation=70, ha="right", fontsize=7)

    axes[2].bar(x, table["max_drawdown"].to_numpy())
    axes[2].set_title("Max drawdown")
    axes[2].set_xticks(x, names, rotation=70, ha="right", fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-config", type=Path, default=ROOT / "shared" / "config.yaml")
    args = parser.parse_args()

    shared = load_yaml(args.shared_config)
    split_spec = SplitSpec.from_config(shared["splits"])
    cost_model = CostModel.from_config(shared["costs"])
    initial_capital = float(shared["initial_capital"])
    rebalance_days = int(shared.get("ppo_rebalance_days", 7))
    ann = float(shared.get("annualization_days", 365))

    out_dir = ensure_dir(ROOT / "comparison" / "results" / "simple_portfolios_13")
    hist_dir = ensure_dir(out_dir / "daily_histories")
    plots_dir = ensure_dir(out_dir / "plots")
    logger = setup_logger("simple_portfolios_13", out_dir / "run.log")

    payload = load_clusters()
    clusters = cluster_membership(payload)
    assets = list(payload["assets"])
    prices = load_prices(assets=assets)
    volumes = load_volumes(assets=assets)
    fwd_all = compute_forward_returns(prices)
    fwd_train = slice_by_split(fwd_all, split_spec, "train").dropna(how="all")
    fwd = slice_by_split(fwd_all, split_spec, "test").dropna(how="all")

    rows: list[dict[str, float | int | str]] = []
    holdings_rows: list[dict[str, str | int]] = []
    curves: dict[str, pd.Series] = {}
    best_assets: list[str] = []
    best_volume_assets: list[str] = []

    for cluster_id, cluster_assets in sorted(clusters.items()):
        cluster_returns = fwd[cluster_assets]
        best_asset = _select_best_asset(fwd_train[cluster_assets])
        best_assets.append(best_asset)
        best_hist = _simulate_portfolio(
            cluster_returns[[best_asset]],
            initial_capital=initial_capital,
            cost_model=cost_model,
            rebalance_days=None,
            force_initial_rebalance_cost=True,
        )
        best_name = f"best_crypto_cluster_{cluster_id}"
        best_hist.to_csv(hist_dir / f"{best_name}.csv")
        best_metrics = compute_metrics(
            best_hist,
            initial_capital=initial_capital,
            periods_per_year=ann,
            turnover_col="turnover",
            cost_col="cost",
        )
        best_metrics["portfolio"] = best_name
        best_metrics["family"] = "best_of_cluster"
        best_metrics["cluster_id"] = int(cluster_id)
        best_metrics["n_assets"] = 1
        best_metrics["selected_asset"] = best_asset
        rows.append(best_metrics)
        holdings_rows.append(
            {
                "portfolio": best_name,
                "family": "best_of_cluster",
                "cluster_id": int(cluster_id),
                "n_assets": 1,
                "assets": best_asset,
            }
        )
        curves[best_name] = best_hist["wealth"]

        ew_hist = _simulate_portfolio(
            cluster_returns,
            initial_capital=initial_capital,
            cost_model=cost_model,
            rebalance_days=rebalance_days,
            force_initial_rebalance_cost=True,
        )
        ew_name = f"equal_weight_cluster_{cluster_id}"
        ew_hist.to_csv(hist_dir / f"{ew_name}.csv")
        ew_metrics = compute_metrics(
            ew_hist,
            initial_capital=initial_capital,
            periods_per_year=ann,
            turnover_col="turnover",
            cost_col="cost",
        )
        ew_metrics["portfolio"] = ew_name
        ew_metrics["family"] = "equal_weight_cluster"
        ew_metrics["cluster_id"] = int(cluster_id)
        ew_metrics["n_assets"] = int(len(cluster_assets))
        ew_metrics["selected_asset"] = ""
        rows.append(ew_metrics)
        holdings_rows.append(
            {
                "portfolio": ew_name,
                "family": "equal_weight_cluster",
                "cluster_id": int(cluster_id),
                "n_assets": int(len(cluster_assets)),
                "assets": ",".join(cluster_assets),
            }
        )
        curves[ew_name] = ew_hist["wealth"]

        vol_asset = _select_best_volume(cluster_assets, prices, volumes, split_spec)
        best_volume_assets.append(vol_asset)
        vol_hist = _simulate_portfolio(
            cluster_returns[[vol_asset]],
            initial_capital=initial_capital,
            cost_model=cost_model,
            rebalance_days=None,
            force_initial_rebalance_cost=True,
        )
        vol_name = f"best_volume_cluster_{cluster_id}"
        vol_hist.to_csv(hist_dir / f"{vol_name}.csv")
        vol_metrics = compute_metrics(
            vol_hist,
            initial_capital=initial_capital,
            periods_per_year=ann,
            turnover_col="turnover",
            cost_col="cost",
        )
        vol_metrics["portfolio"] = vol_name
        vol_metrics["family"] = "best_volume_cluster"
        vol_metrics["cluster_id"] = int(cluster_id)
        vol_metrics["n_assets"] = 1
        vol_metrics["selected_asset"] = vol_asset
        rows.append(vol_metrics)
        holdings_rows.append(
            {
                "portfolio": vol_name,
                "family": "best_volume_cluster",
                "cluster_id": int(cluster_id),
                "n_assets": 1,
                "assets": vol_asset,
            }
        )
        curves[vol_name] = vol_hist["wealth"]

    combo_hist = _simulate_portfolio(
        fwd[best_assets],
        initial_capital=initial_capital,
        cost_model=cost_model,
        rebalance_days=None,
        force_initial_rebalance_cost=True,
    )
    combo_name = "best_of_each_cluster"
    combo_hist.to_csv(hist_dir / f"{combo_name}.csv")
    combo_metrics = compute_metrics(
        combo_hist,
        initial_capital=initial_capital,
        periods_per_year=ann,
        turnover_col="turnover",
        cost_col="cost",
    )
    combo_metrics["portfolio"] = combo_name
    combo_metrics["family"] = "best_of_each_cluster"
    combo_metrics["cluster_id"] = -1
    combo_metrics["n_assets"] = int(len(best_assets))
    combo_metrics["selected_asset"] = ",".join(best_assets)
    rows.append(combo_metrics)
    holdings_rows.append(
        {
            "portfolio": combo_name,
            "family": "best_of_each_cluster",
            "cluster_id": -1,
            "n_assets": int(len(best_assets)),
            "assets": ",".join(best_assets),
        }
    )
    curves[combo_name] = combo_hist["wealth"]

    vol_combo_hist = _simulate_portfolio(
        fwd[best_volume_assets],
        initial_capital=initial_capital,
        cost_model=cost_model,
        rebalance_days=None,
        force_initial_rebalance_cost=True,
    )
    vol_combo_name = "best_volume_of_each_cluster"
    vol_combo_hist.to_csv(hist_dir / f"{vol_combo_name}.csv")
    vol_combo_metrics = compute_metrics(
        vol_combo_hist,
        initial_capital=initial_capital,
        periods_per_year=ann,
        turnover_col="turnover",
        cost_col="cost",
    )
    vol_combo_metrics["portfolio"] = vol_combo_name
    vol_combo_metrics["family"] = "best_volume_of_each_cluster"
    vol_combo_metrics["cluster_id"] = -1
    vol_combo_metrics["n_assets"] = int(len(best_volume_assets))
    vol_combo_metrics["selected_asset"] = ",".join(best_volume_assets)
    rows.append(vol_combo_metrics)
    holdings_rows.append(
        {
            "portfolio": vol_combo_name,
            "family": "best_volume_of_each_cluster",
            "cluster_id": -1,
            "n_assets": int(len(best_volume_assets)),
            "assets": ",".join(best_volume_assets),
        }
    )
    curves[vol_combo_name] = vol_combo_hist["wealth"]

    ew_all_hist = _simulate_portfolio(
        fwd[assets],
        initial_capital=initial_capital,
        cost_model=cost_model,
        rebalance_days=rebalance_days,
        force_initial_rebalance_cost=True,
    )
    ew_all_name = "equal_weight_all"
    ew_all_hist.to_csv(hist_dir / f"{ew_all_name}.csv")
    ew_all_metrics = compute_metrics(
        ew_all_hist,
        initial_capital=initial_capital,
        periods_per_year=ann,
        turnover_col="turnover",
        cost_col="cost",
    )
    ew_all_metrics["portfolio"] = ew_all_name
    ew_all_metrics["family"] = "equal_weight_all"
    ew_all_metrics["cluster_id"] = -1
    ew_all_metrics["n_assets"] = int(len(assets))
    ew_all_metrics["selected_asset"] = ""
    rows.append(ew_all_metrics)
    holdings_rows.append(
        {
            "portfolio": ew_all_name,
            "family": "equal_weight_all",
            "cluster_id": -1,
            "n_assets": int(len(assets)),
            "assets": ",".join(assets),
        }
    )
    curves[ew_all_name] = ew_all_hist["wealth"]

    table = pd.DataFrame(rows)
    order = [
        "portfolio",
        "family",
        "cluster_id",
        "n_assets",
        "selected_asset",
        "final_wealth",
        "cumulative_return",
        "cagr",
        "ann_vol",
        "sharpe",
        "sortino",
        "calmar",
        "max_drawdown",
        "var_95",
        "cvar_95",
        "avg_turnover",
        "cumulative_cost_drag",
    ]
    table = table[order]
    table.to_csv(out_dir / "performance_table.csv", index=False)
    pd.DataFrame(holdings_rows).to_csv(out_dir / "holdings.csv", index=False)

    _plot_equity(curves, plots_dir / "equity_curves.png")
    _plot_drawdowns(curves, plots_dir / "drawdowns.png")
    _plot_return_vol_mdd(table, plots_dir / "return_vol_mdd.png")
    logger.info("Generated %d portfolios in %s", len(table), out_dir)


if __name__ == "__main__":
    main()

