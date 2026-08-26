"""Build per-cluster feature panels for LNN training (no look-ahead)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _log(series: pd.Series) -> pd.Series:
    return np.log(series.clip(lower=1e-12))


def _drawdown(price: pd.Series, window: int, min_periods: int) -> pd.Series:
    peak = price.rolling(window, min_periods=min_periods).max()
    return (peak - price) / peak.replace(0.0, np.nan)


def build_asset_features(
    price: pd.Series,
    volume: pd.Series,
    *,
    rolling_window: int = 20,
    ewma_span: int = 20,
    min_periods: int = 10,
) -> pd.DataFrame:
    log_p = _log(price)
    returns = price.pct_change()
    vol_vel = _log(volume).diff()
    ewma_vol = returns.ewm(span=ewma_span, min_periods=min_periods).std()
    features = pd.DataFrame(
        {
            "ret_1d": returns,
            "ret_5d": price.pct_change(5),
            "ret_20d": price.pct_change(20),
            "ret_60d": price.pct_change(60),
            "price_velocity": log_p.diff(),
            "price_acceleration": log_p.diff().diff(),
            "ewma_vol": ewma_vol,
            "vol_z": (
                (ewma_vol - ewma_vol.rolling(rolling_window, min_periods=min_periods).mean())
                / ewma_vol.rolling(rolling_window, min_periods=min_periods).std().replace(0, np.nan)
            ),
            "vol_60d": returns.rolling(60, min_periods=min_periods).std(),
            "dd_20d": _drawdown(price, 20, min_periods),
            "dd_60d": _drawdown(price, 60, min_periods),
            "volume_velocity": vol_vel,
            "rel_volume": volume
            / volume.rolling(rolling_window, min_periods=min_periods).mean().replace(0, np.nan),
            "momentum_z": (
                (log_p - log_p.rolling(rolling_window, min_periods=min_periods).mean())
                / log_p.rolling(rolling_window, min_periods=min_periods).std().replace(0, np.nan)
            ),
        },
        index=price.index,
    )
    return features


def _cluster_mean_pairwise_corr(
    returns: pd.DataFrame,
    window: int = 20,
    min_periods: int = 10,
) -> pd.Series:
    """Causal rolling mean pairwise correlation across cluster assets."""
    n = returns.shape[1]
    if n < 2:
        return pd.Series(0.0, index=returns.index)

    out = np.full(len(returns), np.nan, dtype=float)
    values = returns.to_numpy(dtype=float)
    for end in range(len(returns)):
        start = max(0, end - window + 1)
        if end - start + 1 < min_periods:
            continue
        chunk = values[start : end + 1]
        # Pairwise complete columns with enough observations.
        valid_cols = np.isfinite(chunk).sum(axis=0) >= min_periods
        if valid_cols.sum() < 2:
            continue
        sub = chunk[:, valid_cols]
        # Drop rows that are all-NaN after column filter.
        row_ok = np.isfinite(sub).any(axis=1)
        sub = sub[row_ok]
        if len(sub) < min_periods:
            continue
        with np.errstate(invalid="ignore"):
            corr = np.corrcoef(sub, rowvar=False)
        if corr.ndim != 2:
            continue
        iu = np.triu_indices_from(corr, k=1)
        pair = corr[iu]
        pair = pair[np.isfinite(pair)]
        if len(pair):
            out[end] = float(np.mean(pair))
    return pd.Series(out, index=returns.index, name="cluster_corr_20d")


def build_cluster_feature_panel(
    prices: pd.DataFrame,
    volumes: pd.DataFrame,
    assets: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Return MultiIndex (crypto, feature) panel and feature name list."""
    frames: list[pd.DataFrame] = []
    feature_names: list[str] | None = None
    for asset in assets:
        feat = build_asset_features(prices[asset], volumes[asset])
        if feature_names is None:
            feature_names = list(feat.columns)
        feat.columns = pd.MultiIndex.from_product(
            [[asset], feat.columns], names=["crypto", "feature"]
        )
        frames.append(feat)
    panel = pd.concat(frames, axis=1).sort_index()

    # Broadcast cluster-level stress correlation onto every asset.
    rets = prices[assets].pct_change()
    cluster_corr = _cluster_mean_pairwise_corr(rets, window=20, min_periods=10)
    corr_frames = []
    for asset in assets:
        col = cluster_corr.rename("cluster_corr_20d").to_frame()
        col.columns = pd.MultiIndex.from_product(
            [[asset], ["cluster_corr_20d"]], names=["crypto", "feature"]
        )
        corr_frames.append(col)
    panel = pd.concat([panel] + corr_frames, axis=1).sort_index(axis=1)
    feature_names = list(dict.fromkeys((feature_names or []) + ["cluster_corr_20d"]))
    return panel, feature_names


def flatten_features(
    features: pd.DataFrame,
    assets: list[str],
    feature_names: list[str],
) -> pd.DataFrame:
    columns = pd.MultiIndex.from_product([assets, feature_names], names=["crypto", "feature"])
    flat = features.reindex(columns=columns).copy()
    flat.columns = [f"{crypto}__{feature}" for crypto, feature in columns]
    return flat
