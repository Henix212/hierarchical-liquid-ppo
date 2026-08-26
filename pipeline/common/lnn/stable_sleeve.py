"""Stablecoin sleeve: EW or mini-LNN over USDT/USDC/DAI for PPO safe allocation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch

from pipeline.common.lnn.inference import cluster_daily_returns, load_frozen_cluster
from pipeline.common.lnn.train import train_cluster_lnn
from shared.costs import CostModel
from shared.data_loaders import compute_forward_returns, load_prices
from shared.splits import SplitSpec
from shared.utils import dump_yaml, ensure_dir

# Same IDs as clustering DEFAULT_EXCLUDE stables subset.
STABLE_ASSETS: list[str] = [
    "tether_825",
    "usd-coin_3408",
    "multi-collateral-dai_4943",
]

# Single-model dir uses cluster_id 0 inside lnn_stable/.
STABLE_LNN_ID = 0

# Compact LNN defaults for 3-asset sleeve (overridable via config).
DEFAULT_STABLE_LNN_CONFIG: dict[str, Any] = {
    "seed": 42,
    "seq_len": 24,
    "batch_size": 64,
    "layer_sizes": [32, 32],
    "cell_type": "cfc",
    "pooling": "mean",
    "include_cash": True,  # can flee to r=0 when stables depeg
    "cash_return": 0.0,
    "lr": 0.001,
    "epochs": 30,
    "patience": 6,
    "turnover_cost_weight": 0.05,
    "turnover_exclude_cash": False,
    "drawdown_weight": 0.25,
    "epochs": 40,
    "patience": 8,
    "cvar_weight": 0.0,
    "cvar_alpha": 0.1,
}


def ew_stable_sleeve_returns(
    index: pd.DatetimeIndex | None = None,
    *,
    assets: list[str] | None = None,
) -> pd.Series:
    """Next-day EW simple returns of major stables (skip NaN per asset/day)."""
    assets = list(assets or STABLE_ASSETS)
    prices = load_prices(assets=assets)
    fwd = compute_forward_returns(prices)
    ew = fwd.mean(axis=1, skipna=True)
    ew.name = "stable"
    if index is None:
        return ew.dropna().astype(float)
    out = ew.reindex(pd.DatetimeIndex(index)).astype(float)
    return out.fillna(0.0)


def train_stable_lnn(
    split_spec: SplitSpec,
    output_dir: Path,
    config: dict[str, Any] | None = None,
    *,
    cost_aware: bool = False,
    turnover_penalty_only: bool = False,
) -> dict[str, Any]:
    """Train mini-LNN on STABLE_ASSETS into ``output_dir/0/``."""
    cfg = {**DEFAULT_STABLE_LNN_CONFIG, **(config or {})}
    output_dir = ensure_dir(output_dir)
    dump_yaml(cfg, output_dir / "config_used.yaml")
    return train_cluster_lnn(
        STABLE_LNN_ID,
        list(STABLE_ASSETS),
        split_spec,
        output_dir,
        cfg,
        cost_aware=cost_aware,
        turnover_penalty_only=turnover_penalty_only,
    )


def lnn_stable_sleeve_returns(
    weights_dir: Path,
    index: pd.DatetimeIndex | None = None,
    *,
    cost_model: CostModel | None = None,
    device: torch.device | None = None,
) -> pd.Series:
    """Daily sleeve returns from a frozen stables LNN (gross or net)."""
    frozen = load_frozen_cluster(STABLE_LNN_ID, weights_dir, device=device)
    daily = cluster_daily_returns(
        frozen,
        split_spec=None,
        split="all",
        cost_model=cost_model,
        device=device,
    )
    col = "net_return" if cost_model is not None else "gross_return"
    series = daily[col].astype(float)
    series.name = "stable"
    if index is None:
        return series.dropna()
    return series.reindex(pd.DatetimeIndex(index)).fillna(0.0)


def resolve_safe_sleeve_returns(
    mode: str,
    *,
    panel_index: pd.DatetimeIndex,
    stable_lnn_dir: Path | None = None,
    split_spec: SplitSpec | None = None,
    lnn_config: dict[str, Any] | None = None,
    cost_aware: bool = False,
    turnover_penalty_only: bool = False,
    cost_model: CostModel | None = None,
    force_retrain: bool = False,
    floor_at_cash: bool = False,
) -> pd.Series | None:
    """Build safe-sleeve daily returns for PPO.

    Modes: ``cash`` (None → env cash_return), ``ew_stables``, ``lnn_stables``.
    If ``floor_at_cash``, clip returns at 0 (never worse than synthetic cash).
    """
    mode = str(mode).lower().strip()
    if mode in {"", "cash", "none"}:
        return None
    if mode == "ew_stables":
        series = ew_stable_sleeve_returns(index=panel_index)
    elif mode == "lnn_stables":
        if stable_lnn_dir is None or split_spec is None:
            raise ValueError("lnn_stables requires stable_lnn_dir and split_spec")
        meta_path = stable_lnn_dir / str(STABLE_LNN_ID) / f"{STABLE_LNN_ID}_meta.json"
        if force_retrain or not meta_path.exists():
            train_stable_lnn(
                split_spec,
                stable_lnn_dir,
                lnn_config,
                cost_aware=cost_aware,
                turnover_penalty_only=turnover_penalty_only,
            )
        series = lnn_stable_sleeve_returns(
            stable_lnn_dir,
            index=panel_index,
            cost_model=cost_model if cost_aware else None,
        )
    else:
        raise ValueError(f"Unknown safe_sleeve mode: {mode!r}")
    if floor_at_cash:
        series = series.clip(lower=0.0)
    return series
