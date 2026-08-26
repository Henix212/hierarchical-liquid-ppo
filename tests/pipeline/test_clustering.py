"""Tests for hierarchical correlation-distance clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from clustering.src.clustering import labels_to_clusters, run_clustering
from clustering.src.feature_engineering import correlation_distance, pairwise_complete_corr
from clustering.src.validation import coherence_report, rolling_stability_ari


def _synthetic_returns(n_days: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D")
    # Two latent factors -> financially coherent groups.
    f1 = rng.normal(0, 0.02, n_days)
    f2 = rng.normal(0, 0.02, n_days)
    data = {
        "a1": f1 + rng.normal(0, 0.005, n_days),
        "a2": f1 + rng.normal(0, 0.005, n_days),
        "a3": f1 + rng.normal(0, 0.005, n_days),
        "b1": f2 + rng.normal(0, 0.005, n_days),
        "b2": f2 + rng.normal(0, 0.005, n_days),
        "b3": f2 + rng.normal(0, 0.005, n_days),
    }
    return pd.DataFrame(data, index=dates)


def test_correlation_distance_bounds():
    rets = _synthetic_returns()
    corr = pairwise_complete_corr(rets)
    dist = correlation_distance(corr)
    assert (dist.values >= -1e-9).all()
    assert (dist.values <= np.sqrt(1.0) + 1e-9).all()
    np.testing.assert_allclose(np.diag(dist), 0.0, atol=1e-12)


def test_clustering_recovers_two_groups():
    rets = _synthetic_returns()
    corr = pairwise_complete_corr(rets)
    dist = correlation_distance(corr)
    result = run_clustering(dist, list(rets.columns), k_min=2, k_max=4)
    clusters = {int(k): v for k, v in result["clusters"].items()}
    # With strong factor structure, silhouette should prefer K>=2 and keep a-group together.
    a_labels = []
    for cid, assets in clusters.items():
        for a in assets:
            if a.startswith("a"):
                a_labels.append(cid)
    assert len(set(a_labels)) == 1


def test_stability_ari_runs():
    rets = _synthetic_returns(n_days=500)
    out = rolling_stability_ari(rets, n_clusters=2, window=200, step=50)
    assert "mean_ari" in out
    assert len(out["pairwise_ari"]) >= 1


def test_coherence_report():
    clusters = {0: ["bitcoin_1", "ethereum_1027"], 1: ["uniswap_7083", "maker_1518"]}
    report = coherence_report(clusters)
    assert report["0"]["tag_counts"]["L1_bluechip"] == 2
    assert report["1"]["tag_counts"]["DeFi"] == 2


def test_labels_to_clusters():
    out = labels_to_clusters(["x", "y", "z"], np.array([0, 1, 0]))
    assert out[0] == ["x", "z"]
    assert out[1] == ["y"]
