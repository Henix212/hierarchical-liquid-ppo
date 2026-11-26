"""HRP allocation sanity checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from comparison.hrp_benchmark import hrp_weights


def test_hrp_weights_simplex():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2020-01-01", periods=120, freq="D")
    rets = pd.DataFrame(rng.normal(0, 0.02, size=(120, 6)), index=idx, columns=list("ABCDEF"))
    w = hrp_weights(rets)
    assert w.shape == (6,)
    assert abs(w.sum() - 1.0) < 1e-8
    assert np.all(w >= -1e-12)
