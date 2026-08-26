"""Portfolio weight / return helpers (simplex, cash leg, turnover, drift)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def n_portfolio_positions(n_assets: int, include_cash: bool) -> int:
    return n_assets + 1 if include_cash else n_assets


def softmax_weights(logits: torch.Tensor) -> torch.Tensor:
    return F.softmax(logits, dim=-1)


def numpy_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def split_weights(
    weights: torch.Tensor,
    include_cash: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not include_cash:
        return weights, None
    return weights[..., :-1], weights[..., -1]


def portfolio_return(
    weights: torch.Tensor,
    asset_returns: torch.Tensor,
    include_cash: bool,
    cash_return: float = 0.0,
) -> torch.Tensor:
    if include_cash:
        crypto_weights, cash_weight = split_weights(weights, include_cash=True)
        assert cash_weight is not None
        return (crypto_weights * asset_returns).sum(dim=-1) + cash_weight * cash_return
    return (weights * asset_returns).sum(dim=-1)


def extended_returns(
    asset_returns: torch.Tensor,
    include_cash: bool,
    cash_return: float = 0.0,
) -> torch.Tensor:
    if not include_cash:
        return asset_returns
    cash_col = torch.full(
        (*asset_returns.shape[:-1], 1),
        cash_return,
        device=asset_returns.device,
        dtype=asset_returns.dtype,
    )
    return torch.cat([asset_returns, cash_col], dim=-1)


def turnover_l1(current: np.ndarray, previous: np.ndarray) -> float:
    return float(np.abs(current - previous).sum())


def drift_weights(weights: np.ndarray, asset_returns: np.ndarray) -> np.ndarray:
    values = weights.astype(np.float64) * (1.0 + asset_returns.astype(np.float64))
    total = float(values.sum())
    if total <= 1e-12:
        return weights.astype(np.float64).copy()
    return (values / total).astype(np.float64)


def assert_simplex(weights: np.ndarray, atol: float = 1e-5) -> None:
    if np.any(weights < -atol):
        raise AssertionError("Weights must be non-negative.")
    totals = weights.sum(axis=-1)
    if not np.allclose(totals, 1.0, atol=atol):
        raise AssertionError("Weights must sum to 1.")
