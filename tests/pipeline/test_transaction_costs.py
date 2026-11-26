"""Accounting checks for turnover × fee costs."""

from __future__ import annotations

import numpy as np

from shared.costs import CostModel, apply_turnover_cost, proportional_cost


def test_proportional_cost_matches_bps():
    assert abs(proportional_cost(1.0, 50.0) - 0.005) < 1e-12
    assert proportional_cost(0.0, 50.0) == 0.0


def test_apply_turnover_cost_identity():
    model = CostModel(fee_bps=50.0, half_spread_bps=0.0, impact_coef=0.0)
    gross = 0.01
    turnover = 0.2
    net, cost = apply_turnover_cost(gross, turnover, model)
    assert abs(cost - model.base_rate * turnover) < 1e-12
    assert abs(net - (gross - cost)) < 1e-12


def test_cost_model_base_rate_includes_spread():
    model = CostModel(fee_bps=10.0, half_spread_bps=5.0)
    assert abs(model.base_rate - 0.0015) < 1e-12


def test_zero_turnover_zero_cost():
    model = CostModel(fee_bps=50.0)
    net, cost = apply_turnover_cost(0.02, 0.0, model)
    assert cost == 0.0
    assert net == 0.02
