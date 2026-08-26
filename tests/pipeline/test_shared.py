"""Unit tests for shared pipeline utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from shared.costs import CostModel, apply_inter_cluster_costs, apply_turnover_cost, ew_net_returns_from_asset_matrix
from shared.portfolio import assert_simplex, drift_weights, numpy_softmax, softmax_weights, turnover_l1
from shared.splits import SplitSpec, slice_by_split
from shared.utils import config_hash, set_seed


def test_set_seed_reproducible():
    set_seed(123)
    a = np.random.rand(5)
    set_seed(123)
    b = np.random.rand(5)
    np.testing.assert_array_equal(a, b)


def test_split_embargo_gap():
    spec = SplitSpec.from_config(
        {
            "train_start": "2020-01-01",
            "train_end": "2022-12-31",
            "val_start": "2023-01-01",
            "val_end": "2023-06-30",
            "embargo_days": 30,
            "test_start": "2023-08-01",
            "test_end": "2023-12-31",
        }
    )
    gap = (spec.test_start - spec.val_end).days
    assert gap >= spec.embargo_days


def test_slice_by_split():
    idx = pd.date_range("2020-01-01", periods=100, freq="D")
    frame = pd.DataFrame({"x": np.arange(100)}, index=idx)
    spec = SplitSpec.from_config(
        {
            "train_start": "2020-01-01",
            "train_end": "2020-02-01",
            "val_start": "2020-02-02",
            "val_end": "2020-02-20",
            "embargo_days": 5,
            "test_start": "2020-02-26",
            "test_end": "2020-03-10",
        }
    )
    train = slice_by_split(frame, spec, "train")
    test = slice_by_split(frame, spec, "test")
    assert train.index.max() <= spec.train_end
    assert test.index.min() >= spec.test_start
    assert len(set(train.index) & set(test.index)) == 0


def test_softmax_simplex():
    logits = torch.randn(4, 5)
    weights = softmax_weights(logits).detach().numpy()
    assert_simplex(weights)


def test_numpy_softmax_simplex():
    weights = numpy_softmax(np.random.randn(3, 4))
    assert_simplex(weights)


def test_turnover_and_drift():
    w0 = np.array([0.5, 0.5])
    r = np.array([0.1, -0.1])
    drifted = drift_weights(w0, r)
    assert_simplex(drifted[None, :])
    assert turnover_l1(w0, drifted) > 0


def test_costs_reduce_returns():
    model = CostModel(fee_bps=25.0, half_spread_bps=0.0, impact_coef=0.0)
    net, cost = apply_turnover_cost(0.01, turnover=0.2, model=model)
    assert cost > 0
    assert net < 0.01

    rets = np.array([0.01, -0.005, 0.002])
    weights = np.array([[0.5, 0.5], [0.8, 0.2], [0.2, 0.8]])
    net_rets, turnover, costs = apply_inter_cluster_costs(rets, weights, model)
    assert np.all(costs >= 0)
    assert np.all(net_rets <= rets + 1e-12)
    assert turnover[1] > 0


def test_ew_costs():
    model = CostModel(fee_bps=50.0, half_spread_bps=0.0, impact_coef=0.0)
    asset = np.random.randn(20, 3) * 0.01
    net, turnover, costs = ew_net_returns_from_asset_matrix(asset, model)
    assert len(net) == 20
    assert costs.sum() > 0


def test_config_hash_stable():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
