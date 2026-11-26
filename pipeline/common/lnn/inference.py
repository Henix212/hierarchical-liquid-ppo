"""Load frozen cluster LNNs and produce daily cluster return panels."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

import torch.nn as nn

from pipeline.common.lnn.dataset import build_sequences, prepare_cluster_panel, transform_sequences
from pipeline.common.lnn.model import build_allocator, normalize_encoder_type
from shared.costs import CostModel, apply_turnover_cost
from shared.portfolio import drift_weights, turnover_l1
from shared.splits import SplitSpec


@dataclass
class FrozenClusterLNN:
    cluster_id: int
    model: nn.Module
    scaler: Any
    assets: list[str]
    include_cash: bool
    cash_return: float
    seq_len: int
    meta: dict[str, Any]


def _cluster_dir(weights_dir: Path, cluster_id: int) -> Path:
    nested = weights_dir / str(cluster_id)
    if (nested / f"{cluster_id}_meta.json").exists():
        return nested
    return weights_dir


def load_frozen_cluster(
    cluster_id: int,
    weights_dir: Path,
    device: torch.device | None = None,
) -> FrozenClusterLNN:
    device = device or torch.device("cpu")
    cdir = _cluster_dir(weights_dir, cluster_id)
    meta = json.loads((cdir / f"{cluster_id}_meta.json").read_text(encoding="utf-8"))
    scaler = joblib.load(cdir / "scaler.pkl")
    encoder_type = normalize_encoder_type(
        str(meta.get("encoder_type", meta.get("cell_type", "cfc")))
    )
    model = build_allocator(
        encoder_type,
        input_dim=int(meta["input_dim"]),
        layer_sizes=list(meta["layer_sizes"]),
        output_dim=int(meta["output_dim"]),
        pooling=str(meta.get("pooling", "mean")),
    )
    state = torch.load(cdir / f"{cluster_id}.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return FrozenClusterLNN(
        cluster_id=cluster_id,
        model=model,
        scaler=scaler,
        assets=list(meta["assets"]),
        include_cash=bool(meta.get("include_cash", True)),
        cash_return=float(meta.get("cash_return", 0.0)),
        seq_len=int(meta.get("seq_len", 24)),
        meta=meta,
    )


@torch.no_grad()
def allocate_cluster_history(
    frozen: FrozenClusterLNN,
    *,
    device: torch.device | None = None,
) -> pd.DataFrame:
    device = device or torch.device("cpu")
    panel = prepare_cluster_panel(frozen.assets)
    x_seq, _y, dates = build_sequences(panel.features, panel.forward_returns, frozen.seq_len)
    x_seq = transform_sequences(frozen.scaler, x_seq)
    tensor = torch.tensor(x_seq, dtype=torch.float32, device=device)
    weights = frozen.model.allocate(tensor).cpu().numpy()
    cols = list(frozen.assets) + (["cash"] if frozen.include_cash else [])
    return pd.DataFrame(weights, index=dates, columns=cols)


def cluster_daily_returns(
    frozen: FrozenClusterLNN,
    *,
    split_spec: SplitSpec | None = None,
    split: str = "all",
    cost_model: CostModel | None = None,
    device: torch.device | None = None,
) -> pd.DataFrame:
    device = device or torch.device("cpu")
    weights_df = allocate_cluster_history(frozen, device=device)
    panel = prepare_cluster_panel(frozen.assets)
    fwd = panel.forward_returns.reindex(weights_df.index)

    if split_spec is not None and split != "all":
        start, end = split_spec.window(split)
        mask = (weights_df.index >= start) & (weights_df.index <= end)
        weights_df = weights_df.loc[mask]
        fwd = fwd.loc[mask]

    n = len(weights_df)
    n_assets = len(frozen.assets)
    gross = np.zeros(n)
    net = np.zeros(n)
    turnover = np.zeros(n)
    costs = np.zeros(n)
    prev_w = weights_df.iloc[0].to_numpy(dtype=np.float64)

    for t in range(n):
        w = weights_df.iloc[t].to_numpy(dtype=np.float64)
        asset_ret = fwd.iloc[t].to_numpy(dtype=np.float64)
        if t > 0:
            prev_ext_ret = (
                np.concatenate(
                    [
                        fwd.iloc[t - 1].to_numpy(dtype=np.float64),
                        np.array([frozen.cash_return]),
                    ]
                )
                if frozen.include_cash
                else fwd.iloc[t - 1].to_numpy(dtype=np.float64)
            )
            drifted = drift_weights(prev_w, prev_ext_ret)
            turnover[t] = turnover_l1(w, drifted)
        else:
            turnover[t] = turnover_l1(w, prev_w)

        crypto_w = w[:n_assets]
        cash_w = float(w[n_assets]) if frozen.include_cash else 0.0
        g = float(crypto_w @ asset_ret) + cash_w * frozen.cash_return
        gross[t] = g
        if cost_model is None:
            net[t] = g
        else:
            net[t], costs[t] = apply_turnover_cost(g, turnover[t], cost_model)
        prev_w = w

    return pd.DataFrame(
        {
            "gross_return": gross,
            "net_return": net,
            "turnover": turnover,
            "cost": costs,
        },
        index=weights_df.index,
    )


BTC_ASSET = "bitcoin_1"
BTC_COL = "btc"


def _btc_gross_returns(index: pd.DatetimeIndex) -> pd.Series:
    """Raw next-day BTC simple returns aligned to decision dates (no LNN)."""
    from shared.data_loaders import compute_forward_returns, load_prices

    prices = load_prices(assets=[BTC_ASSET])
    fwd = compute_forward_returns(prices[[BTC_ASSET]]).iloc[:, 0]
    return fwd.reindex(index).astype(float)


def build_lnn_returns_panel(
    cluster_ids: list[int],
    weights_dir: Path,
    *,
    split_spec: SplitSpec | None = None,
    split: str = "all",
    cost_model: CostModel | None = None,
    device: torch.device | None = None,
    include_btc_sleeve: bool = False,
) -> pd.DataFrame:
    series: dict[Any, pd.Series] = {}
    for cid in cluster_ids:
        frozen = load_frozen_cluster(cid, weights_dir, device=device)
        daily = cluster_daily_returns(
            frozen,
            split_spec=split_spec,
            split=split,
            cost_model=cost_model,
            device=device,
        )
        col = "net_return" if cost_model is not None else "gross_return"
        series[int(cid)] = daily[col]
    panel = pd.DataFrame(series).sort_index().dropna(how="any")
    panel.columns = [int(c) for c in panel.columns]
    if include_btc_sleeve:
        btc = _btc_gross_returns(panel.index)
        panel[BTC_COL] = btc
        panel = panel.dropna(how="any")
    return panel
