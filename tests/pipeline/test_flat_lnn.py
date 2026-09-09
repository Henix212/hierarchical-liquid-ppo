"""Tests for flat LNN universe selection and panel construction."""

from __future__ import annotations

from clustering.src.data_processing import DEFAULT_EXCLUDE
from pipeline.common.lnn.dataset import prepare_cluster_panel
from pipeline.common.lnn.universe import load_risk_universe
from shared.portfolio import n_portfolio_positions
from shared.splits import SplitSpec


def test_load_risk_universe_excludes_stables():
    spec = SplitSpec.from_config(
        {
            "train_start": "2019-01-01",
            "train_end": "2021-06-30",
            "val_start": "2021-07-01",
            "val_end": "2021-12-31",
            "embargo_days": 30,
            "test_start": "2022-01-01",
            "test_end": "2024-12-31",
        }
    )
    assets = load_risk_universe(spec, min_coverage=0.70)
    assert len(assets) >= 10
    assert not any(a in DEFAULT_EXCLUDE for a in assets)
    assert "bitcoin_1" in assets


def test_flat_panel_output_dim_matches_assets():
    spec = SplitSpec.from_config(
        {
            "train_start": "2019-01-01",
            "train_end": "2021-06-30",
            "val_start": "2021-07-01",
            "val_end": "2021-12-31",
            "embargo_days": 30,
            "test_start": "2022-01-01",
            "test_end": "2024-12-31",
        }
    )
    assets = load_risk_universe(spec, min_coverage=0.70)[:8]
    panel = prepare_cluster_panel(assets)
    assert panel.forward_returns.shape[1] == len(assets)
    assert n_portfolio_positions(len(assets), include_cash=False) == len(assets)
