"""Helpers to build equal-weight cluster sleeve returns (causal, no LNN)."""

from __future__ import annotations

import pandas as pd

from shared.data_loaders import compute_forward_returns, load_prices


def ew_cluster_returns(assets: list[str], index: pd.DatetimeIndex) -> pd.Series:
    """Equal-weight next-day simple returns of `assets`, aligned to `index`."""
    if not assets:
        return pd.Series(0.0, index=index, dtype=float)
    prices = load_prices(assets=assets)
    fwd = compute_forward_returns(prices[assets]).reindex(index)
    return fwd.mean(axis=1, skipna=True)


def apply_ew_fallback_on_val(
    panel: pd.DataFrame,
    clusters: dict[int, list[str]],
    *,
    val_start: pd.Timestamp,
    val_end: pd.Timestamp,
    initial_capital: float = 10_000.0,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    On the validation window only, compare each LNN sleeve to EW of the same
    cluster. If LNN final wealth < EW, replace that column for the whole panel
    (train/val/test of the fold) with EW returns.

    Returns (new_panel, sleeve_source) where sleeve_source maps cluster id →
    \"lnn\" | \"ew\".
    """
    out = panel.copy()
    # Drop legacy btc sleeve if present.
    if "btc" in out.columns:
        out = out.drop(columns=["btc"])
    # Normalize column labels to int where possible.
    rename = {}
    for c in out.columns:
        try:
            rename[c] = int(c)
        except (TypeError, ValueError):
            rename[c] = c
    out = out.rename(columns=rename)

    val = out.loc[(out.index >= val_start) & (out.index <= val_end)]
    sources: dict[str, str] = {}
    for cid, assets in sorted(clusters.items()):
        if cid not in out.columns:
            continue
        ew = ew_cluster_returns(assets, out.index)
        if val.empty:
            sources[str(cid)] = "lnn"
            continue
        aligned = pd.DataFrame({"lnn": val[cid], "ew": ew.reindex(val.index)}).dropna()
        if len(aligned) < 2:
            sources[str(cid)] = "lnn"
            continue
        lnn_w = float(initial_capital * (1.0 + aligned["lnn"]).cumprod().iloc[-1])
        ew_w = float(initial_capital * (1.0 + aligned["ew"]).cumprod().iloc[-1])
        if lnn_w < ew_w:
            out[cid] = ew.reindex(out.index)
            sources[str(cid)] = "ew"
        else:
            sources[str(cid)] = "lnn"
    return out, sources
