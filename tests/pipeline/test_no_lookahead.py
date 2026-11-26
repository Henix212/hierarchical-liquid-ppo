"""Causal / no-lookahead guards for splits and regime features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from comparison.momentum_benchmark import _momentum_weights
from comparison.regimes import label_regimes
from shared.splits import SplitSpec


def test_split_test_after_embargo():
    # Explicit gap ≥ embargo (shared config uses calendar year boundaries).
    spec = SplitSpec.from_config(
        {
            "train_start": "2019-01-01",
            "train_end": "2021-06-30",
            "val_start": "2021-07-01",
            "val_end": "2021-11-30",
            "embargo_days": 30,
            "test_start": "2022-01-01",
            "test_end": "2022-12-31",
        }
    )
    assert (spec.test_start - spec.val_end).days >= spec.embargo_days


def test_regime_labels_causal_to_future_shock():
    idx = pd.date_range("2022-01-01", periods=200, freq="D")
    rng = np.random.default_rng(0)
    rets = pd.Series(rng.normal(0.001, 0.02, size=len(idx)), index=idx)
    labels = label_regimes(rets, mom_window=30, vol_window=10)
    rets_mut = rets.copy()
    rets_mut.iloc[-1] = 1.0
    labels_mut = label_regimes(rets_mut, mom_window=30, vol_window=10)
    assert labels.iloc[50] == labels_mut.iloc[50]


def test_momentum_weights_causal_window():
    idx = pd.date_range("2021-01-01", periods=60, freq="D")
    cols = ["a", "b", "c"]
    data = np.zeros((60, 3))
    data[-10:, 0] = 0.01
    data[-10:, 1] = -0.01
    past = pd.DataFrame(data, index=idx, columns=cols)
    w = _momentum_weights(past, lookback=10, top_quantile=0.34, weight_scheme="equal")
    assert w[0] > w[1]
