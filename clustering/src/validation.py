"""Stability and financial-coherence checks for clustering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import adjusted_rand_score

from clustering.src.clustering import condensed_distance, fit_hierarchical, labels_to_clusters
from clustering.src.feature_engineering import correlation_distance, pairwise_complete_corr


KNOWN_GROUP_HINTS: dict[str, str] = {
    "bitcoin_1": "L1_bluechip",
    "ethereum_1027": "L1_bluechip",
    "binance-coin_1839": "exchange",
    "solana_5426": "L1_alt",
    "cardano_2010": "L1_alt",
    "polkadot-new_6636": "L1_alt",
    "avalanche_5805": "L1_alt",
    "uniswap_7083": "DeFi",
    "chainlink_1975": "oracle_infra",
    "aave": "DeFi",
    "maker_1518": "DeFi",
    "curve-dao-token_6538": "DeFi",
    "the-sandbox_6210": "metaverse",
    "axie-infinity_6783": "metaverse",
    "dogecoin_74": "meme",
    "shiba-inu_5994": "meme",
    "usd-coin_3408": "stable",
    "tether_825": "stable",
    "multi-collateral-dai_4943": "stable",
}


def rolling_stability_ari(
    log_returns: pd.DataFrame,
    n_clusters: int,
    window: int = 365,
    step: int = 90,
    method: str = "average",
) -> dict[str, Any]:
    assets = list(log_returns.columns)
    windows: list[dict[str, Any]] = []
    label_history: list[np.ndarray] = []

    start = 0
    while start + window <= len(log_returns):
        chunk = log_returns.iloc[start : start + window]
        corr = pairwise_complete_corr(chunk)
        dist = correlation_distance(corr)
        labels = fit_hierarchical(dist, n_clusters=n_clusters, method=method)
        label_history.append(labels)
        windows.append(
            {
                "start": str(chunk.index[0].date()),
                "end": str(chunk.index[-1].date()),
            }
        )
        start += step

    aris: list[float] = []
    for i in range(1, len(label_history)):
        aris.append(float(adjusted_rand_score(label_history[i - 1], label_history[i])))

    return {
        "windows": windows,
        "pairwise_ari": aris,
        "mean_ari": float(np.mean(aris)) if aris else float("nan"),
        "min_ari": float(np.min(aris)) if aris else float("nan"),
    }


def coherence_report(clusters: dict[int, list[str]]) -> dict[str, Any]:
    """Sanity check vs coarse known crypto groupings (not used as the clustering method)."""
    summary: dict[str, Any] = {}
    for cid, assets in clusters.items():
        tags = [KNOWN_GROUP_HINTS.get(a, "other") for a in assets]
        counts: dict[str, int] = {}
        for tag in tags:
            counts[tag] = counts.get(tag, 0) + 1
        summary[str(cid)] = {
            "size": len(assets),
            "tag_counts": counts,
            "assets": assets,
        }
    return summary


def save_dendrogram(
    dist: pd.DataFrame,
    assets: list[str],
    path: Path,
    method: str = "average",
) -> None:
    condensed = condensed_distance(dist)
    Z = linkage(condensed, method=method)
    fig, ax = plt.subplots(figsize=(14, 6))
    dendrogram(Z, labels=assets, leaf_rotation=90, ax=ax, color_threshold=0)
    ax.set_title("Correlation-distance hierarchical clustering")
    ax.set_ylabel("Distance")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_diagnostics(
    output_dir: Path,
    clustering_result: dict[str, Any],
    stability: dict[str, Any],
    coherence: dict[str, Any],
    dist: pd.DataFrame,
    assets: list[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "silhouette_scores.json").write_text(
        json.dumps(clustering_result["silhouette_scores"], indent=2),
        encoding="utf-8",
    )
    (output_dir / "stability_ari.json").write_text(
        json.dumps(stability, indent=2),
        encoding="utf-8",
    )
    (output_dir / "coherence_report.json").write_text(
        json.dumps(coherence, indent=2),
        encoding="utf-8",
    )
    rationale = {
        "method": "Hierarchical agglomerative clustering on Lopez-de-Prado correlation distance",
        "distance": clustering_result["distance"],
        "linkage": clustering_result["linkage_method"],
        "chosen_k": clustering_result["n_clusters"],
        "best_silhouette": clustering_result["best_silhouette"],
        "stability_mean_ari": stability.get("mean_ari"),
        "notes": (
            "Clusters group assets that co-move (low distance = high correlation). "
            "K chosen by maximizing silhouette on the precomputed distance matrix "
            "using the training window only. Rolling ARI measures assignment stability."
        ),
    }
    (output_dir / "rationale.json").write_text(
        json.dumps(rationale, indent=2),
        encoding="utf-8",
    )
    save_dendrogram(dist, assets, output_dir / "dendrogram.png")
