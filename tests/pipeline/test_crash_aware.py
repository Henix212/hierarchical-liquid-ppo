"""Unit tests for crash-aware PortfolioLoss and meta-cash PPO env."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from pipeline.common.lnn.losses import PortfolioLoss
from pipeline.common.ppo.env import HierarchicalPortfolioEnv
from shared.costs import CostModel
from shared.portfolio import assert_simplex
from shared.splits import SplitSpec


def test_turnover_excludes_cash_leg():
    """Moving weight from crypto into cash should not count as turnover when excluded."""
    loss = PortfolioLoss(
        include_cash=True,
        turnover_cost_weight=1.0,
        fee_rate=0.0,
        turnover_exclude_cash=True,
        drawdown_weight=0.0,
        cvar_weight=0.0,
    )
    # Batch of 1: two cryptos + cash.
    prev = torch.tensor([[0.5, 0.5, 0.0]])
    # All risk moved into cash — crypto L1 change = 1.0, full L1 = 2.0.
    cur = torch.tensor([[0.0, 0.0, 1.0]])
    returns = torch.tensor([[0.01, -0.01]])
    # With exclude_cash, turnover on crypto only = |0-0.5|+|0-0.5| = 1.0
    t = loss._turnover(cur, prev)
    assert torch.isclose(t, torch.tensor([1.0]))

    loss_full = PortfolioLoss(
        include_cash=True,
        turnover_cost_weight=1.0,
        fee_rate=0.0,
        turnover_exclude_cash=False,
    )
    t_full = loss_full._turnover(cur, prev)
    assert torch.isclose(t_full, torch.tensor([2.0]))
    # Sanity: loss is finite
    assert torch.isfinite(loss(cur, returns, prev))


def test_drawdown_and_cvar_terms_finite():
    loss = PortfolioLoss(
        include_cash=True,
        turnover_cost_weight=0.0,
        drawdown_weight=0.5,
        cvar_weight=0.3,
        cvar_alpha=0.1,
    )
    weights = torch.softmax(torch.randn(32, 3), dim=-1)
    returns = torch.randn(32, 2) * 0.02
    prev = torch.full((32, 3), 1.0 / 3)
    val = loss(weights, returns, prev)
    assert torch.isfinite(val)


def test_meta_cash_env_action_dim_and_conservation():
    n_days = 120
    n_clusters = 3
    idx = pd.date_range("2023-01-01", periods=n_days, freq="D")
    # Zero returns → wealth conserved absent costs.
    panel = pd.DataFrame(np.zeros((n_days, n_clusters)), index=idx, columns=list(range(n_clusters)))
    spec = SplitSpec.from_config(
        {
            "train_start": "2023-01-01",
            "train_end": "2023-03-31",
            "val_start": "2023-04-01",
            "val_end": "2023-04-15",
            "embargo_days": 2,
            "test_start": "2023-04-18",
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
        include_meta_cash=True,
        cash_return=0.0,
        cost_model=CostModel(fee_bps=0, half_spread_bps=0, impact_coef=0),
    )
    assert env.action_space.shape == (n_clusters + 1,)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape

    # Prefer cash heavily.
    action = np.array([-5.0, -5.0, -5.0, 5.0])
    *_, info = env.step(action)
    assert_simplex(info["weights"][None, :])
    assert abs(info["wealth"] - 10_000.0) < 1e-6
    assert info["weights"][-1] > 0.5


def test_stress_cash_bonus_improves_reward_in_drawdown():
    n_days = 120
    n_clusters = 2
    idx = pd.date_range("2023-01-01", periods=n_days, freq="D")
    # First weeks up, then crash — rolling DD becomes positive.
    rets = np.zeros((n_days, n_clusters))
    rets[30:50] = 0.02
    rets[50:80] = -0.03
    panel = pd.DataFrame(rets, index=idx, columns=[0, 1])
    spec = SplitSpec.from_config(
        {
            "train_start": "2023-01-01",
            "train_end": "2023-04-30",
            "val_start": "2023-05-01",
            "val_end": "2023-05-10",
            "embargo_days": 1,
            "test_start": "2023-05-12",
            "test_end": "2023-05-20",
        }
    )
    kwargs = dict(
        split_spec=spec,
        split="train",
        initial_capital=10_000.0,
        rebalance_days=7,
        apply_costs=False,
        include_meta_cash=True,
        cash_return=0.0,
        drawdown_penalty=0.35,
        cost_model=CostModel(fee_bps=0, half_spread_bps=0, impact_coef=0),
    )
    env_no = HierarchicalPortfolioEnv(panel, stress_cash_bonus=0.0, **kwargs)
    env_yes = HierarchicalPortfolioEnv(
        panel, stress_cash_bonus=0.4, stress_dd_threshold=0.06, **kwargs
    )
    # Drive into drawdown with risk-on, then compare cash-heavy step reward.
    risk_on = np.array([5.0, 5.0, -5.0])
    cash_on = np.array([-5.0, -5.0, 5.0])
    for env in (env_no, env_yes):
        env.reset(seed=0)
        for _ in range(6):
            env.step(risk_on)
    _, r_no, *_ = env_no.step(cash_on)
    _, r_yes, *_ = env_yes.step(cash_on)
    assert r_yes >= r_no

    # Below threshold: cash bonus should not apply (same reward as bonus=0 for equal cash).
    env_thr = HierarchicalPortfolioEnv(
        panel, stress_cash_bonus=0.4, stress_dd_threshold=0.99, **kwargs
    )
    env_thr.reset(seed=0)
    env_no.reset(seed=0)
    for _ in range(2):
        env_thr.step(cash_on)
        env_no.step(cash_on)
    _, r_thr, *_ = env_thr.step(cash_on)
    _, r_base, *_ = env_no.step(cash_on)
    assert abs(r_thr - r_base) < 1e-9
