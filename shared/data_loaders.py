"""Market data loaders for the hierarchical research pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shared.utils import PROJECT_ROOT

DEFAULT_PRICE = PROJECT_ROOT / "data" / "processed" / "df_price_cleaned.parquet"
DEFAULT_VOLUME = PROJECT_ROOT / "data" / "processed" / "df_vol_cleaned.parquet"
DEFAULT_MCAP = PROJECT_ROOT / "data" / "processed" / "df_mkt_cap_cleaned.parquet"
DEFAULT_UNIVERSE = PROJECT_ROOT / "data" / "processed" / "filtered_cryptos.txt"
DEFAULT_CLUSTERS = PROJECT_ROOT / "clustering" / "results" / "clusters.json"


def _read_time_indexed_parquet(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame.index = pd.to_datetime(frame.index)
    return frame.sort_index()


def load_universe(path: Path | None = None) -> list[str]:
    path = path or DEFAULT_UNIVERSE
    assets = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [a for a in assets if a]


def load_prices(
    path: Path | None = None,
    assets: list[str] | None = None,
) -> pd.DataFrame:
    frame = _read_time_indexed_parquet(path or DEFAULT_PRICE)
    if assets is not None:
        missing = [a for a in assets if a not in frame.columns]
        if missing:
            raise KeyError(f"Missing price columns: {missing[:10]}")
        frame = frame[assets]
    return frame


def load_volumes(
    path: Path | None = None,
    assets: list[str] | None = None,
) -> pd.DataFrame:
    frame = _read_time_indexed_parquet(path or DEFAULT_VOLUME)
    if assets is not None:
        missing = [a for a in assets if a not in frame.columns]
        if missing:
            raise KeyError(f"Missing volume columns: {missing[:10]}")
        frame = frame[assets]
    return frame


def load_market_caps(
    path: Path | None = None,
    assets: list[str] | None = None,
) -> pd.DataFrame:
    frame = _read_time_indexed_parquet(path or DEFAULT_MCAP)
    if assets is not None:
        missing = [a for a in assets if a not in frame.columns]
        if missing:
            raise KeyError(f"Missing mcap columns: {missing[:10]}")
        frame = frame[assets]
    return frame


def load_liquid_universe(
    min_coverage: float = 0.8,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Return assets present in filtered list with sufficient price coverage."""
    candidates = load_universe()
    prices = load_prices()
    volumes = load_volumes()
    available = [a for a in candidates if a in prices.columns and a in volumes.columns]
    prices = prices[available]
    volumes = volumes[available]
    if start is not None:
        prices = prices.loc[prices.index >= pd.Timestamp(start)]
        volumes = volumes.loc[volumes.index >= pd.Timestamp(start)]
    if end is not None:
        prices = prices.loc[prices.index <= pd.Timestamp(end)]
        volumes = volumes.loc[volumes.index <= pd.Timestamp(end)]

    coverage = prices.notna().mean()
    assets = coverage[coverage >= min_coverage].index.tolist()
    return assets, prices[assets], volumes[assets]


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices.astype(float).clip(lower=1e-12)).diff()


def compute_simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.astype(float).pct_change()


def compute_forward_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Next-day simple return aligned to decision date (no look-ahead when used as target)."""
    return prices.astype(float).pct_change().shift(-1)


def load_clusters(path: Path | None = None) -> dict[str, Any]:
    path = path or DEFAULT_CLUSTERS
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "clusters" not in payload:
        raise ValueError(f"clusters.json missing 'clusters' key: {path}")
    return payload


def cluster_membership(payload: dict[str, Any]) -> dict[int, list[str]]:
    raw = payload["clusters"]
    return {int(k): list(v) for k, v in raw.items()}


def assignments_series(payload: dict[str, Any]) -> pd.Series:
    rows: dict[str, int] = {}
    for cluster_id, assets in cluster_membership(payload).items():
        for asset in assets:
            rows[asset] = int(cluster_id)
    return pd.Series(rows, name="cluster_id").sort_index()
