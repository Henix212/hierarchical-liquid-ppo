"""Financially justified hierarchical clustering (corr-distance + balanced bisection)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score


def condensed_distance(dist: pd.DataFrame) -> np.ndarray:
    values = dist.to_numpy(dtype=float, copy=True)
    if np.isnan(values).any():
        fill = np.nanmax(values)
        if not np.isfinite(fill):
            fill = 1.0
        values = np.nan_to_num(values, nan=fill)
    np.fill_diagonal(values, 0.0)
    values = 0.5 * (values + values.T)
    return squareform(values, checks=False)


def _linkage_children(Z: np.ndarray, n_leaves: int) -> dict[int, list[int]]:
    """Map each linkage node id -> list of original leaf indices."""
    children: dict[int, list[int]] = {i: [i] for i in range(n_leaves)}
    for i, (a, b, _dist, _count) in enumerate(Z):
        node = n_leaves + i
        children[node] = children[int(a)] + children[int(b)]
    return children


def recursive_bisection_labels(
    dist: pd.DataFrame,
    n_clusters: int,
    method: str = "average",
) -> np.ndarray:
    """
    HRP-style recursive bisection.

    Seriate assets via hierarchical clustering leaf order, then repeatedly
    bisect the largest cluster at its midpoint until K groups remain.
    """
    n = dist.shape[0]
    if n_clusters < 2 or n_clusters > n:
        raise ValueError(f"n_clusters must be in [2, {n}]")
    condensed = condensed_distance(dist)
    Z = linkage(condensed, method=method)
    order = list(leaves_list(Z))
    clusters: list[list[int]] = [order]

    while len(clusters) < n_clusters:
        sizes = [len(c) for c in clusters]
        idx = int(np.argmax(sizes))
        if sizes[idx] <= 1:
            break
        members = clusters.pop(idx)
        mid = len(members) // 2
        mid = min(max(mid, 1), len(members) - 1)
        clusters.append(members[:mid])
        clusters.append(members[mid:])

    labels = np.zeros(n, dtype=int)
    for cid, members in enumerate(clusters):
        for leaf in members:
            labels[leaf] = cid
    return labels


def choose_k_by_silhouette(
    dist: pd.DataFrame,
    k_min: int = 3,
    k_max: int = 8,
    method: str = "average",
    tolerance: float = 0.03,
    min_cluster_size: int = 4,
) -> tuple[int, dict[int, float], np.ndarray]:
    condensed = condensed_distance(dist)
    square = squareform(condensed, checks=False)
    scores: dict[int, float] = {}
    labels_by_k: dict[int, np.ndarray] = {}
    k_max = min(k_max, dist.shape[0] // min_cluster_size)
    k_max = max(k_max, k_min)

    for k in range(k_min, k_max + 1):
        labels = recursive_bisection_labels(dist, n_clusters=k, method=method)
        sizes = np.bincount(labels)
        if sizes.min() < min_cluster_size:
            continue
        if len(np.unique(labels)) < 2:
            continue
        score = float(silhouette_score(square, labels, metric="precomputed"))
        scores[k] = score
        labels_by_k[k] = labels

    if not scores:
        # Fallback: plain fcluster without size constraint.
        Z = linkage(condensed, method=method)
        for k in range(k_min, min(k_max, dist.shape[0] - 1) + 1):
            labels = fcluster(Z, t=k, criterion="maxclust") - 1
            scores[k] = float(silhouette_score(square, labels, metric="precomputed"))
            labels_by_k[k] = labels.astype(int)

    best_score = max(scores.values())
    candidates = [k for k, s in scores.items() if s >= best_score - tolerance]
    best_k = max(candidates)
    return best_k, scores, labels_by_k[best_k]


def labels_to_clusters(assets: list[str], labels: np.ndarray) -> dict[int, list[str]]:
    clusters: dict[int, list[str]] = {}
    for asset, label in zip(assets, labels, strict=True):
        clusters.setdefault(int(label), []).append(asset)
    return {k: sorted(v) for k, v in sorted(clusters.items())}


def fit_hierarchical(
    dist: pd.DataFrame,
    n_clusters: int,
    method: str = "average",
) -> np.ndarray:
    return recursive_bisection_labels(dist, n_clusters=n_clusters, method=method)


def run_clustering(
    dist: pd.DataFrame,
    assets: list[str],
    k_min: int = 3,
    k_max: int = 8,
    method: str = "average",
    tolerance: float = 0.03,
    min_cluster_size: int = 4,
) -> dict[str, Any]:
    best_k, scores, labels = choose_k_by_silhouette(
        dist,
        k_min=k_min,
        k_max=k_max,
        method=method,
        tolerance=tolerance,
        min_cluster_size=min_cluster_size,
    )
    clusters = labels_to_clusters(assets, labels)
    return {
        "n_clusters": best_k,
        "silhouette_scores": {str(k): v for k, v in scores.items()},
        "best_silhouette": scores[best_k],
        "labels": labels.tolist(),
        "clusters": {str(k): v for k, v in clusters.items()},
        "linkage_method": method,
        "distance": "sqrt(0.5*(1-corr))",
        "partition": "hrp_recursive_bisection",
        "silhouette_tolerance": tolerance,
        "min_cluster_size": min_cluster_size,
    }
