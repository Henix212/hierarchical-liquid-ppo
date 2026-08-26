"""Tests for hierarchical PPO env dollar accounting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.common.ppo.env import HierarchicalPortfolioEnv
from shared.costs import CostModel
from shared.portfolio import assert_simplex
from shared.splits import SplitSpec


def _panel(n_days: int = 120, n_clusters: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2023-01-01", periods=n_days, freq="D")
    data = rng.normal(0.001, 0.02, size=(n_days, n_clusters))
    return pd.DataFrame(data, index=idx, columns=list(range(n_clusters)))


def test_env_dollar_conservation_no_costs():
    panel = _panel()
    spec = SplitSpec.from_config(
        {
            "train_start": "2023-01-01",
            "train_end": "2023-03-01",
            "val_start": "2023-03-02",
            "val_end": "2023-03-20",
            "embargo_days": 5,
            "test_start": "2023-03-26",
            "test_end": "2023-04-30",
        }
    )
    env = HierarchicalPortfolioEnv(
        panel,
        split_spec=spec,
        split="train",
        initial_capital=10_000.0,
        rebalance_days=7,
        apply_costs=False,
        cost_model=CostModel(fee_bps=0.0, half_spread_bps=0.0, impact_coef=0.0),
    )
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    for _ in range(5):
        action = np.ones(env.n_clusters)
        obs, reward, term, trunc, info = env.step(action)
        assert_simplex(info["weights"][None, :])
        assert info["wealth"] > 0
        if term:
            break


def test_costs_reduce_wealth():
    panel = _panel()
    spec = SplitSpec.from_config(
        {
            "train_start": "2023-01-01",
            "train_end": "2023-04-01",
            "val_start": "2023-04-02",
            "val_end": "2023-04-10",
            "embargo_days": 2,
            "test_start": "2023-04-13",
            "test_end": "2023-04-30",
        }
    )
    env0 = HierarchicalPortfolioEnv(
        panel, split_spec=spec, split="train", apply_costs=False,
        cost_model=CostModel(fee_bps=0, half_spread_bps=0, impact_coef=0),
    )
    env1 = HierarchicalPortfolioEnv(
        panel, split_spec=spec, split="train", apply_costs=True,
        cost_model=CostModel(fee_bps=50, half_spread_bps=0, impact_coef=0),
    )
    env0.reset(seed=0)
    env1.reset(seed=0)
    # Alternate actions to force turnover.
    actions = [np.array([5.0, -5.0, 0.0]), np.array([-5.0, 5.0, 0.0])]
    w0 = w1 = None
    for i in range(4):
        a = actions[i % 2]
        *_, info0 = env0.step(a)
        *_, info1 = env1.step(a)
        w0, w1 = info0["wealth"], info1["wealth"]
    assert w1 < w0
