"""Build a daily asset-return panel for flat PPO (no cluster LNNs)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from shared.data_loaders import compute_forward_returns, load_prices, load_volumes
from shared.splits import SplitSpec


def select_top_assets_by_volume(
    assets: list[str],
    split_spec: SplitSpec,
    *,
    max_assets: int | None,
) -> list[str]:
    if max_assets is None or max_assets <= 0 or len(assets) <= max_assets:
        return list(assets)
    vols = load_volumes(assets=assets)
    train = vols.loc[
        (vols.index >= split_spec.train_start) & (vols.index <= split_spec.train_end)
    ]
    score = train.mean(axis=0).sort_values(ascending=False)
    return [a for a in score.index.tolist() if a in assets][: int(max_assets)]


def build_asset_returns_panel(
    assets: list[str],
    *,
    fillna: float = 0.0,
) -> pd.DataFrame:
    prices = load_prices(assets=assets)
    fwd = compute_forward_returns(prices[assets]).astype(np.float64)
    return fwd.fillna(fillna)
