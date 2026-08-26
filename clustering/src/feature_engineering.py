"""Correlation-distance and related financially motivated features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def correlation_matrix(log_returns: pd.DataFrame, min_periods: int = 60) -> pd.DataFrame:
    return log_returns.corr(min_periods=min_periods)


def correlation_distance(corr: pd.DataFrame) -> pd.DataFrame:
    """Lopez de Prado / HRP distance: d(i,j) = sqrt(0.5 * (1 - corr(i,j)))."""
    clipped = corr.astype(float).clip(-1.0, 1.0)
    values = np.sqrt(0.5 * (1.0 - clipped.to_numpy(dtype=float))).copy()
    np.fill_diagonal(values, 0.0)
    return pd.DataFrame(values, index=corr.index, columns=corr.columns)


def pairwise_complete_corr(log_returns: pd.DataFrame) -> pd.DataFrame:
    """Correlation using pairwise complete observations (handles staggered listings)."""
    return log_returns.corr(method="pearson")
