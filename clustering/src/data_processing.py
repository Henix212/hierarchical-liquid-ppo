"""Load, clean, align price panels and compute log-returns for clustering."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from shared.data_loaders import (
    compute_log_returns,
    load_liquid_universe,
)
from shared.splits import SplitSpec, slice_by_split
from shared.utils import PROJECT_ROOT, ensure_dir

# Stables / wrappers are the cash / synthetic proxies; exclude from risk clustering.
DEFAULT_EXCLUDE = {
    "usd-coin_3408",
    "tether_825",
    "multi-collateral-dai_4943",
    "binance-usd_4687",
    "trueusd_2563",
    "paxos-standard_3330",
    "wrapped-bitcoin_3717",
    "weth_2396",
    "bitcoin-bep2_4023",
    "tether-gold_5176",
    "pax-gold_4705",
}


def load_clustering_panel(
    min_coverage: float = 0.70,
    split_spec: SplitSpec | None = None,
    exclude_assets: set[str] | None = None,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    start = split_spec.train_start if split_spec else None
    end = split_spec.train_end if split_spec else None
    assets, prices, volumes = load_liquid_universe(
        min_coverage=min_coverage,
        start=start,
        end=end,
    )
    exclude = exclude_assets if exclude_assets is not None else DEFAULT_EXCLUDE
    assets = [a for a in assets if a not in exclude]
    prices = prices[assets]
    volumes = volumes[assets]
    log_rets = compute_log_returns(prices)
    valid_mask = log_rets.notna().mean() >= min_coverage
    assets = valid_mask[valid_mask].index.tolist()
    prices = prices[assets]
    volumes = volumes[assets]
    return assets, prices, volumes


def training_log_returns(
    prices: pd.DataFrame,
    split_spec: SplitSpec,
) -> pd.DataFrame:
    log_rets = compute_log_returns(prices)
    train = slice_by_split(log_rets, split_spec, "train")
    # Require pairwise observations: drop rows that are all-NaN after first diff.
    return train.dropna(how="all")


def persist_clustering_inputs(
    prices: pd.DataFrame,
    log_returns: pd.DataFrame,
    assets: list[str],
    output_dir: Path | None = None,
) -> Path:
    output_dir = ensure_dir(output_dir or (PROJECT_ROOT / "clustering" / "data"))
    prices.to_parquet(output_dir / "prices_train.parquet")
    log_returns.to_parquet(output_dir / "log_returns_train.parquet")
    (output_dir / "assets.txt").write_text("\n".join(assets) + "\n", encoding="utf-8")
    return output_dir
